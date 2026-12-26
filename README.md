# Crop & Weed Segmentation – Sugar Beets 2016, CWFID, WeedMap

Segmentation sémantique à 3 classes (0 = sol, 1 = culture, 2 = adventice).
Comparaison de **U-Net**, **DeepLabV3+** et **SegFormer**, avec 3 graines par modèle.

## Équipe et rôles

| Membre | Rôle | Dossiers / fichiers principaux |
|---|---|---|
| [Nom 1] | Données : téléchargement, masques 3 classes, découpage, augmentation, statistiques | `src/datasets.py`, `scripts/make_splits.py`, `scripts/class_stats.py` |
| [Nom 2] | U-Net + contribution (NIR + perte pondérée), ablation | `configs/unet_*.yaml` |
| [Nom 3] | DeepLabV3+ + robustesse | `configs/deeplab_*.yaml`, `scripts/robustness.py` |
| [Nom 4] | SegFormer + XAI | `configs/segformer_*.yaml`, `scripts/xai.py` |
| [Nom 5] | Évaluation, temps d'inférence, généralisation CWFID, GitHub, rapport | `src/evaluate.py`, `src/metrics.py` |

## Installation

```bash
pip install -r requirements.txt
```

## Données (à ne jamais pousser sur GitHub)

```
data/
├── sugarbeets/   images/rgb/*.png  images/nir/*.png  masks/*.png
├── cwfid/        images/*.png      masks/*.png       train_test_split.yaml
└── weedmap/      (tuiles RedEdge-M)
```

Les masques doivent déjà être convertis en 3 classes (0 sol, 1 culture, 2 adventice).

## Workflow

```bash
# 1. Découpage unique, partagé par tous (par journée d'enregistrement)
python scripts/make_splits.py --dataset sugarbeets --root data/sugarbeets --out splits/sugarbeets.json

# 2. Statistiques des classes par ensemble
python scripts/class_stats.py --split splits/sugarbeets.json --root data/sugarbeets

# 3. Entraînement (une graine)
python -m src.train --config configs/unet_rgb.yaml --seed 17

# 4. Toutes les graines d'un modèle
bash scripts/run_seeds.sh configs/unet_rgb.yaml

# 5. Évaluation sur le test (poids choisis sur la validation)
python -m src.evaluate --config configs/unet_rgb.yaml --seed 17
```

## Règles communes (obligatoires)

1. **Même `splits/*.json` pour tout le monde.** Ne jamais le régénérer sans prévenir l'équipe.
2. **Découpage par journée d'enregistrement** (Sugar Beets) ou par carte (WeedMap), jamais au hasard.
3. **Découpage avant augmentation** ; augmentation sur l'entraînement uniquement.
4. **Graines : 17, 42, 73** (101 et 137 si le temps le permet).
5. **Choix des poids sur la validation.** Le test ne sert qu'à l'évaluation finale.
6. Chaque entraînement écrit dans `results/<expérience>/seed<graine>/` : `config.yaml`, `history.csv`, `best.pt`, `train_time.txt`.
7. On pousse le code et les CSV, **pas** les données ni les poids (`.gitignore`).

## Pièges connus

- **CWFID** : l'image 028 apparaît dans le train ET le test du fichier officiel. `make_splits.py` la retire du test.
- **CWFID** n'a pas de vraie couleur : canaux (Rouge, Infrarouge, Rouge). Pour la généralisation, on entraîne sur Sugar Beets avec `channels: rnr`.
- **Sugar Beets** : ~21 Go d'annotations ; ne télécharger que ce qui est nécessaire.

## Expériences

| # | Expérience | Configs |
|---|---|---|
| E1 | Comparaison des 3 modèles, RGB | `unet_rgb`, `deeplab_rgb`, `segformer_rgb` |
| E2 | Ablation U-Net (référence, +NIR, +perte pondérée, +les deux) | `unet_rgb_ce`, `unet_rgbn_ce`, `unet_rgb_wce`, `unet_rgbn_wce` |
| E4 | Généralisation Sugar Beets → CWFID (canaux R, NIR, R) | `*_rnr` |
| E5 | Robustesse (optionnel) | `scripts/robustness.py` |
