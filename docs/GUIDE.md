# Suivi des exigences du guide

« Fait » = le résultat est dans le dépôt. « Prêt » = le code est testé, le résultat dépend du lancement des notebooks.

| Partie du guide | Exigence | Où | État |
|---|---|---|---|
| 1. Données | Images brutes + annotations, avant / après augmentation | `scripts/data_figures.py` → `figures/donnees/` | **Fait** |
| | Tableau et barres des classes par ensemble | `scripts/class_stats.py` → `results/class_stats_*/` | **Fait** (images, pixels et nombre d'objets par classe ; objets = composantes connexes d'au moins 20 pixels) |
| | Découpage sans fuite, identifiants enregistrés | `scripts/make_splits.py` → `splits/` | **Fait** |
| | Doublons entre ensembles | `results/class_stats_*/doublons.txt` | **Fait** : 0 image identique entre ensembles |
| 2. Modèles | Schémas et théorie de chaque modèle | Rapport | À rédiger |
| | Hyperparamètres et leur justification | `configs/`, `results/*/config.yaml` | À rédiger |
| | Perte et métrique (train / validation), taux d'apprentissage, époque retenue | `figures/*/courbes_*.png` | Prêt |
| | 3 graines, scores individuels, moyenne ± écart-type | `per_seed.csv`, `summary.csv` | Prêt, commencer par la graine 17 |
| 3. XAI | Grad-CAM + métriques (localisation, fidélité) | `scripts/xai.py` → `figures/xai/` | Prêt (hors YOLO) |
| 4. Évaluation | IoU, Dice, précision, rappel, F1, temps, mémoire | `metrics_*.json`, `summary.csv` | Prêt |
| | Matrices de confusion, IoU par classe, faux positifs / négatifs, bons et mauvais cas | `scripts/make_figures.py` | Prêt |
| | **Généralisation A → B sans réentraînement** | `scripts/generalisation.py` → `figures/generalisation/` | Prêt |
| | Robustesse (bruit, flou, luminosité, JPEG) | `scripts/robustesse.py` → `figures/robustesse/` | Prêt |
| | YOLO : seuil choisi sur la validation, mAP, courbes PR et F1 | `scripts/seuil_yolo.py` → `figures/yolo/` | Prêt |
| 5. Comparaison | Entre modèles : performance et temps | `figures/*/miou_vs_temps.png` | Prêt |
| | Ablation : référence, + A, + B, + A et B | `configs/ablation/` | Prêt |
| | État de l'art (You 2020, Celikkan 2023, Sa 2018, Amato 2026) | Rapport | À rédiger avec les différences de protocole |
| | Petits / grands objets, scènes simples / complexes, éclairage, journée | `scripts/analyse_objets.py` → `figures/analyse_*/` | Prêt |
| 6. et 7. | Discussion et conclusion | Rapport | Après les résultats |
| 8. et 9. | Références, versions, commandes, contributions, reproduction par un autre membre | `README.md`, rapport | À compléter |
