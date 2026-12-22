# Plan de la suite (choisi par Jonathan le 16/12 : options 1 et 3)

Jonathan veut viser haut. Rester honnête : ne rien promettre, tout mesurer, tout publier.

## Option 1 : un modèle meilleur sur les rouleaux inconnus (avant le 31/12)

But : un gain sur PHerc0841 et PHerc1447 avec un intervalle au-dessus de zéro, pas seulement sur le 846. C'est ce
que le jury demande (« diverse real data, not one cherry-picked region »).

1. **Chercher des données** (sur Hugging Face, le bucket S3 public, GitHub, le Substack) : étiquettes 3D ou 2D
   humaines à 8–9 µm sur d'autres rouleaux, hors 0841, 1447 (tests) et hors tiers supérieur des volumes GP 2027.
   Candidats sûrs : traits à la main de vincentl065 sur PHerc0846B (`labels_3d`, à convertir en Parquet stos avec
   `tools/to_stos.py` ou un petit convertisseur), étiquettes 846A d'ici, rappel stos (5 rouleaux). 846B devient
   alors donnée d'entraînement : il ne sert plus de test.
2. **Écrire `docs/preregistration_v2.md`, daté, et le commiter AVANT tout entraînement** : données, recette,
   règle de choix (sur un jeu de validation qui n'est pas un test), tests (0841, 1447, et un 3e rouleau inconnu si
   on en trouve un avec des étiquettes), critères. Comparer à v8b et à `wise05`.
3. Idées à pré-enregistrer (une ou deux, pas plus, le quota GPU est limité) : plus de rappel (0,7), moins de mises
   à jour (le gain 846B est là dès u250), taux d'apprentissage plus bas, moyenne de poids WiSE.
4. Construire les données (`make_replay.py`, conversion 846B), lister les zones (`list_training_regions.py`),
   tester la fin du script sur CPU (`POST_ONLY=1`), puis lancer sur Kaggle (≤ 2 sessions longues).
5. Bootstrap contre v8b et wise05 (`compare_models.py`), images avant/après aux réglages figés, nouvelle section du
   rapport, nouveaux textes Discord et formulaire pour Jonathan.

## Option 3 : dossier pour le 3D Ink Detection Prize (date limite : 10/01/2027, 23 h 59 heure du Pacifique)

(Règles ci-dessous lues le 16/12 et en partie dépassées : Jonathan parle le 22/12 de « texte lisible dans au moins
5 régions réservées ». Les relire sur la page du prix le jour même et noter la date de lecture : la page fait foi.)

Règles (page des prix) : prédiction sur un cube d'au plus 2,5 mm (256³ à 9 µm), sans segmentation ni maillage,
mêmes poids pour tous les rouleaux, aucune donnée du tiers supérieur des volumes GP 2027 à l'entraînement (ni le
modèle de départ), liste de chaque volume et région d'entraînement avec coordonnées, code + poids + données
d'entraînement publics sous licence ouverte (NC accepté) avant la date limite, script d'inférence sur un volume
entier ou une plage de z, instructions, court texte de méthode. Le jury peut donner une partie du prix aux
meilleurs même si personne n'atteint le seuil (10 lettres lisibles dans 5 rouleaux réservés).

1. Choisir le modèle : `wise05`, ou celui de l'option 1 s'il est meilleur sur les rouleaux inconnus.
2. Inférence : `python -m vesuvius.ink_detection.stos.infer --checkpoint M.pt --volume URL --resolution 0 --bbox
   z0 y0 x0 z1 y1 x1 --out pred.ome.zarr`. Le modèle lit des cubes de 128³ (view_side 128 : 1,2 mm à 9,36 µm) et
   mélange les cubes voisins par une fenêtre gaussienne (permis). Vérifier que la normalisation n'utilise que le
   cube. Écrire `tools/infer_zroi.py` (plage de z sur tout le volume), le tester sur CPU sur un petit cube.
3. Lignée : stos de base entraîné sur 6 rouleaux (1667, 0139, Paris4, 0814, 0009B, 0500P2), aucun du GP 2027 ;
   Lift9 v8b avec son garde-fou (rouleaux autorisés seulement) ; nos données : 846A + rappel. Vérifier la source
   amont pour stos de base.
4. Livrables : `docs/3d_ink_prize.md` (méthode, lignée, zones d'entraînement, commande), script, brouillon des
   réponses au formulaire pour Jonathan.

**Mise à jour du 22/12 :** idée 2 finie, négative (`docs/result_idee2.md`) : sur 0306B, reader-v3 figé dans le
pont d'ericnyt est le meilleur bras ; l'affiner sur les images du pont ne paie pas. Suite demandée par Jonathan le
22/12 (détail dans `STATE.md`, section « Reprise ») : finir les textes de l'idée 2 (Discord, poids sur Hugging Face,
lien figé), puis l'option 3 (prix 3D, 10/01) : recherche d'abord (règles à jour, ponts publics, Lift9, stos, fils
Discord), 2 ou 3 pistes chiffrées montrées à Jonathan avant tout GPU. Le choix du modèle (point 1 ci-dessous) est à
revoir à la lumière de l'idée 2 : le plan d'origine partait de `wise05` (stos), avant les ponts.

**Mise à jour du 22/12, suite :** prix 3D (option 3) **arrêté par Jonathan**, aucun GPU. Recherche d'une idée pour les
Progress Prizes de janvier : « rien de solide » (tableau dans `STATE.md`). Pause jusqu'à une nouvelle demande de Jonathan.

**Mise à jour du 17/12 :** 1b fini (arrêt (c), résultat négatif publié dans `docs/result_1b.md`). Suite décidée
par Jonathan : idée 2 = lecteur adapté aux ponts + épaisseur de tranche (voir `STATE.md` et `RULES.md`), test unique
PHerc0306B w074, publication avant le 28/12 ; dossier 3D (option 3) avant le 10/01.

**Mise à jour du 16/12 après-midi :** l'option 1 est devenue l'idée 1, variante 1b (`handoff/idee1_liste.md`,
qui remplace `docs/preregistration_v2.md` pour l'instant ; une copie publique dans `docs/` est à prévoir avant le
texte). 0841 et 1447 ne sont plus des rouleaux inconnus (corpus mix28 des Chen, puis arrêt (c) de 1b) : ce sont
des résultats secondaires déjà regardés ; le test de 1b est PHerc0306B w074. Le post Discord et le formulaire
sont déjà partis (Jonathan, 16/12), avec une correction : voir `submission_drafts.md` et `STATE.md`. Le plan
ci-dessous est gardé comme historique.

## Soumissions (décidé par Jonathan le 16/12 : une seule fois, à la fin ; dépassé, voir la mise à jour plus haut)

- Progress Prize de décembre : UN seul formulaire, envoyé par Jonathan au plus tard le 30/12 (marge d'un jour), avec
  le travail actuel + les résultats de l'option 1, bons ou mauvais. Si l'option 1 n'est pas finie le 29/12, préparer
  quand même le texte avec ce qui existe : ne jamais rater la date.
- 3D Ink Detection Prize : formulaire à part, avant le 10/01/2027.
- Conseillé à Jonathan, à lui de décider : poster déjà sur Discord (#robots) pour dater le travail.
- Préparer pour Jonathan les textes Discord et formulaire mis à jour ; il les envoie lui-même.
