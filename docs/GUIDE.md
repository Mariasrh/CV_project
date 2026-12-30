# Suivi des exigences du guide

« Fait » = le résultat est dans le dépôt ou dans le rapport. Les 33 entraînements (11 configurations × 3 graines) sont terminés.

| Partie du guide | Exigence | Où | État |
|---|---|---|---|
| 1. Données | Images brutes + annotations, avant / après augmentation | `scripts/data_figures.py` → `figures/donnees/` | **Fait** |
| | Tableau et barres des classes par ensemble | `scripts/class_stats.py` → `results/class_stats_*/` | **Fait** (images, pixels et nombre d'objets par classe ; objets = composantes connexes d'au moins 20 pixels) |
| | Découpage sans fuite, identifiants enregistrés | `scripts/make_splits.py` → `splits/` | **Fait** |
| | Doublons entre ensembles | `results/class_stats_*/doublons.txt` | **Fait** : 0 image identique entre ensembles |
| 2. Modèles | Schémas et théorie de chaque modèle | Rapport | **Fait** |
| | Hyperparamètres et leur justification | `configs/`, `results/*/config.yaml` | **Fait** |
| | Perte et métrique (train / validation), taux d'apprentissage, époque retenue | `figures/*/courbes_*.png` | **Fait** |
| | 3 graines, scores individuels, moyenne ± écart-type | `per_seed.csv`, `summary.csv` | **Fait** : `scripts/bilan_graines.py` → `figures/bilan/` |
| 3. XAI | Grad-CAM + métriques (localisation, fidélité) | `scripts/xai.py` → `figures/xai/` | **Fait** sur Sugar Beets, graine 17 (hors YOLO) ; WeedMap en cours |
| 4. Évaluation | IoU, Dice, précision, rappel, F1, temps, mémoire | `metrics_*.json`, `summary.csv` | **Fait** |
| | Matrices de confusion, IoU par classe, faux positifs / négatifs, bons et mauvais cas | `scripts/make_figures.py` | **Fait** |
| | **Généralisation A → B sans réentraînement** | `scripts/generalisation.py` → `figures/generalisation/` | **Fait** |
| | Robustesse (bruit, flou, luminosité, JPEG) | `scripts/robustesse.py` → `figures/robustesse/` | **Fait** |
| | YOLO : seuil choisi sur la validation, mAP, courbes PR et F1 | `scripts/seuil_yolo.py` → `figures/yolo/` | **Fait** |
| 5. Comparaison | Entre modèles : performance et temps | `figures/*/miou_vs_temps.png` | **Fait** |
| | Ablation : référence, + A, + B, + A et B | `configs/ablation/` | **Fait** |
| | État de l'art (Milioto 2018, Li 2025, Ramos 2026, Amato 2026) | Rapport | **Fait** |
| | Petits / grands objets, scènes simples / complexes, éclairage, journée | `scripts/analyse_objets.py` → `figures/analyse_*/` | **Fait** |
| 6. et 7. | Discussion et conclusion | Rapport | **Fait** |
| 8. et 9. | Références, versions, commandes, contributions, reproduction par un autre membre | `README.md`, rapport | Contributions à compléter (noms) |
