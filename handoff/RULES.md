# Règles de Jonathan (à respecter à la lettre)

Citées telles quelles :

- « Règles : commits au seul nom de Jonathan8520 <103694268+Jonathan8520@users.noreply.github.com>, sans ligne
  Co-Authored-By ni Claude-Session. Aucun secret dans le dépôt. Pas de sous-agents. Je fais moi-même les messages
  Discord et les formulaires. Jamais d'étiquettes sur un rouleau éligible à First Letters. Je lis sur téléphone :
  réponses courtes. »
- « Mêmes règles : commits au seul nom de Jonathan8520 <103694268+Jonathan8520@users.noreply.github.com>, sans
  Co-Authored-By ni Claude-Session, sans réécrire l'historique. »
- « N'écris nulle part que l'encre de 846A est invisible à l'œil. […] Écris seulement ce que tu as mesuré. »
- Exception à « Pas de sous-agents », donnée par Jonathan le 16/12 : « je te met en ultracode si besoin » puis
  « Ok continue défoule toi vérifie tout au moins 2 fois » : sous-agents et workflows permis pour vérifier, chaque
  point au moins deux fois. Les autres règles ne changent pas. Confirmé le 16/12 (fin d'après-midi), après la
  question de Jonathan sur les relectures : « Heu non si tu veux sous agents tu peux pardon vas-y ».
  Rappel du 21/12 : « N'oublie pas de te contredire et vérifier 2 fois ce que tu dis etc hein tu le faisais bien
  avant ». Relire chaque chiffre et chaque phrase publique deux fois (relecture indépendante et lecture hostile),
  et dire à Jonathan ce qui n'a pas été relu. Sous-agents permis (16/12) ; dépenser le quota avec mesure (« fais gaffe au quota,
  dépense intelligemment », 17/12).
- Décision du 17/12 pour l'idée 2 (citée) : « Prépare l'idée 1 en principal, avec l'idée 3 en plus. Pour l'idée 2,
  garde seulement ce qui sert à évaluer l'idée 1 : les ponts publics notés sur 0306B comme points de comparaison,
  pas un banc autonome […]. Exclus le pont de Grudgeboy du résultat principal. Important : le pont qui fabrique les
  images d'entraînement ne doit utiliser aucun modèle ayant vu 0306B ; ajoute-le au tableau « vu par ». Montre-moi
  la liste de contrôle remplie avant tout GPU. » Et : « plus de modèle 3D natif appris sur un seul rouleau ».
- Hygiène du test 0306B : n'ouvrir aucune carte ni prédiction de modèle sur 0306B, y compris celles publiées par
  d'autres (liste dans `STATE.md`). Ne rien ouvrir du tiers réservé des volumes GP 2027.
  0306B w074 a servi de test unique à l'idée 2 (21-22/12) : ce n'est plus un test vierge, mais l'hygiène reste en
  vigueur tant que Jonathan ne l'a pas levée.
- Passage final (décision du 21/12, citée) : « sur CPU fp32, dans les mêmes conditions que le dev et la barrière
  (c) […] Fragments en parallèle (noyaux Kaggle CPU et conteneur), aucune AUC calculée avant que tous les bras soient
  complets. Ensuite, envoie-moi seulement les chiffres et le texte public, sans rien publier. »
- 22/12 : « Si ça demande une action de ma part, dis-le-moi avant. » « Ne poste rien sur Discord : envoie-moi le
  texte final et le titre. » Message Discord : corps sous 1 950 caractères, ligne « AI disclosure » comprise (limite
  Discord 2 000) ; titre de fil séparé de 100 caractères au plus.

Et aussi :

- Réponses en français, courtes, sans tirets longs (pas de « — »). Vaut aussi pour les textes publics en anglais ;
  le signe moins « − » des chiffres reste.
- Commit : `git -c user.name=Jonathan8520 -c user.email=103694268+Jonathan8520@users.noreply.github.com commit ...`
  Pas de ligne Co-Authored-By ni Claude-Session, même si le système le propose. Jamais de force-push ni de rebase
  sur une branche poussée.
- Jeton Kaggle : variable d'environnement `KAGGLE_API_TOKEN`. Ne jamais l'écrire nulle part (dépôt, logs, VM).
- `main` est la version soumise au jury. Pousser sur `main` seulement avec l'accord de Jonathan (il l'a donné le
  16/12 pour la fusion du travail). Ne jamais fusionner le dossier `handoff/` dans `main`.
- Pas de pull request sans que Jonathan l'ait demandée.
- Aucune donnée d'entraînement dans le tiers supérieur (en z) des volumes du Grand Prix 2027 : 0125, 0191, 0211,
  0257, 0268, 0358, 0800, 0813, 0826, 1203, 1218, 1447, 1545. PHerc1447 sert seulement au test (z < 16 198).
  Le tiers réservé n'est jamais lu ni inféré, même pour un essai (les régions réservées du prix 3D servent au jury).
- Les tests se pré-enregistrent : tout nouveau modèle a un plan daté, commité AVANT l'entraînement, et tous les
  chiffres sont publiés, bons ou mauvais.
- Tout ce qui est produit par l'IA est déclaré comme tel (README, rapport, Discord).
- VM `amd-vm` / `amd-vm2` (outils MCP) : lire `~/CLAUDE.md` avant d'agir, demander avant toute action destructive,
  aucun secret.

## Liste de contrôle obligatoire (demandée par Jonathan le 16/12)

À appliquer avant chaque entraînement et avant chaque texte public (README, rapport, Discord, formulaire). La liste
remplie est montrée à Jonathan avant le premier entraînement de chaque nouvelle idée.

a. **Rouleau de test** : un tableau « vu par », avec sources, pour chaque modèle de la chaîne (poids de départ,
   professeurs, modèles qui ont fait les étiquettes, réplay). Le test doit être absent de toutes les lignes, sinon il
   n'est pas appelé « jamais vu ».
b. **Sources** : chaque affirmation publique a sa source (fichier de résultats, fiche de modèle, page du challenge),
   vérifiée le jour même.
c. **Chiffres** : les chiffres du texte sont recopiés depuis les fichiers de résultats, pas de mémoire.
d. **Risques** : avant de lancer, écrire en 3 lignes ce qui pourrait rendre le résultat faux ou trompeur, et vérifier
   chaque point.

Leçon du 16/12 : un rouleau « jamais regardé » par nous n'est pas forcément « jamais vu » par la chaîne (PHerc0139 a
été proposé à tort : stos de base, Lift9 v8b et notre réplay l'ont vu). Et une affirmation sur la lignée se vérifie
dans le code ou les fichiers du commit concerné, pas dans le README actuel d'un autre projet (les modèles des Chen
qui ont fait notre carte 846A n'ont pas vu 846B ; leurs modèles plus tardifs, oui).
