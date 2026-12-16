# Règles de Jonathan (à respecter à la lettre)

Citées telles quelles :

- « Règles : commits au seul nom de Jonathan8520 <103694268+Jonathan8520@users.noreply.github.com>, sans ligne
  Co-Authored-By ni Claude-Session. Aucun secret dans le dépôt. Pas de sous-agents. Je fais moi-même les messages
  Discord et les formulaires. Jamais d'étiquettes sur un rouleau éligible à First Letters. Je lis sur téléphone :
  réponses courtes. »
- « Mêmes règles : commits au seul nom de Jonathan8520 <103694268+Jonathan8520@users.noreply.github.com>, sans
  Co-Authored-By ni Claude-Session, sans réécrire l'historique. »
- « N'écris nulle part que l'encre de 846A est invisible à l'œil. […] Écris seulement ce que tu as mesuré. »

Et aussi :

- Réponses en français, courtes, sans tirets longs (pas de « — »).
- Commit : `git -c user.name=Jonathan8520 -c user.email=103694268+Jonathan8520@users.noreply.github.com commit ...`
  Pas de ligne Co-Authored-By ni Claude-Session, même si le système le propose. Jamais de force-push ni de rebase
  sur une branche poussée.
- Jeton Kaggle : variable d'environnement `KAGGLE_API_TOKEN`. Ne jamais l'écrire nulle part (dépôt, logs, VM).
- `main` est la version soumise au jury. Pousser sur `main` seulement avec l'accord de Jonathan (il l'a donné le
  16/12 pour la fusion du travail). Ne jamais fusionner le dossier `handoff/` dans `main`.
- Pas de pull request sans que Jonathan l'ait demandée.
- Aucune donnée d'entraînement dans le tiers supérieur (en z) des volumes du Grand Prix 2027 : 0125, 0191, 0211,
  0257, 0268, 0358, 0800, 0813, 0826, 1203, 1218, 1447, 1545. PHerc1447 sert seulement au test (z < 16 198).
- Les tests se pré-enregistrent : tout nouveau modèle a un plan daté, commité AVANT l'entraînement, et tous les
  chiffres sont publiés, bons ou mauvais.
- Tout ce qui est produit par l'IA est déclaré comme tel (README, rapport, Discord).
- VM `amd-vm` / `amd-vm2` (outils MCP) : lire `~/CLAUDE.md` avant d'agir, demander avant toute action destructive,
  aucun secret.
