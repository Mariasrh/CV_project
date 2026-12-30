# Crop & Weed Segmentation – Sugar Beets 2016, CWFID, WeedMap

Segmentation sémantique à 3 classes (0 = sol, 1 = culture, 2 = adventice).
**5 modèles** comparés, avec des modèles différents selon le dataset, et 3 graines par entraînement.

## Les modèles

| Modèle | Famille | Encodeur | Bibliothèque |
|---|---|---|---|
| U-Net | CNN encodeur-décodeur | ResNet-34 (ImageNet) | segmentation_models_pytorch |
| U-Net++ | CNN, connexions imbriquées | ResNet-34 (ImageNet) | segmentation_models_pytorch |
| DeepLabV3+ | CNN multi-échelle (ASPP) | ResNet-50 (ImageNet) | segmentation_models_pytorch |
| SegFormer-B0 | Transformer | MiT-B0 (ImageNet) | transformers (Hugging Face) |
| YOLO11-seg (n) | Détecteur + masques d'instances | CSP (COCO) | ultralytics |

## Quels modèles pour quel dataset

| Dataset | Modèles entraînés | Rôle |
|---|---|---|
| **Sugar Beets 2016** (robot, grand) | U-Net, U-Net++, DeepLabV3+, YOLO11-seg | Comparaison principale + ablation (U-Net) |
| **CWFID** (60 images, carottes) | U-Net++, SegFormer-B0, YOLO11-seg | Comparaison directe avec Amato et al. 2026 |
| **WeedMap** (drone, multispectral) | DeepLabV3+, SegFormer-B0, U-Net++ | RGB contre multispectral (R, G, B, NIR, RE) |
| **Généralisation** | U-Net++ et YOLO11-seg entraînés sur Sugar Beets (R, NIR, R), testés sur CWFID **sans réentraînement** | Exigée par le guide |

## Ordre de travail

1. **Sugar Beets** : `notebooks/02_sugarbeets_complet.ipynb` (tout automatique, sauvegarde sur Google Drive, reprise après coupure).
2. **WeedMap**.
3. **CWFID pour le test** : généralisation avec les poids Sugar Beets (R, NIR, R), et `notebooks/01_projet_cwfid_complet.ipynb`.

## Équipe et rôles

| Membre | Rôle | Fichiers principaux |
|---|---|---|
| 1 | Données : téléchargement, conversion des 3 datasets, découpages, statistiques des classes, conversion YOLO | `scripts/prepare_*.py`, `scripts/make_splits.py`, `scripts/class_stats.py`, `scripts/masks_to_yolo.py` |
| 2 | U-Net et U-Net++ (Sugar Beets, CWFID, WeedMap) + ablation | `configs/*/unet*.yaml` |
| 3 | DeepLabV3+ et YOLO11-seg | `configs/*/deeplab*.yaml`, `configs/*/yolo*.yaml`, `src/yolo_*.py` |
| 4 | SegFormer + XAI (Grad-CAM, Attention Rollout) | `configs/*/segformer*.yaml`, `scripts/xai.py` (à écrire) |
| 5 | Évaluation, généralisation, robustesse, tableau état de l'art, GitHub, rapport | `src/evaluate.py`, `src/metrics.py`, `scripts/robustness.py` (à écrire) |

## Installation

```bash
pip install -r requirements.txt
```

## Préparation des données (membre 1) — les données ne vont JAMAIS sur GitHub

```bash
# 1. Conversion au format du projet (vérifier les couleurs / dossiers en haut de chaque script)
python scripts/download_sugarbeets.py --work <dossier temporaire> --max-images 1000   # archives officielles, ~21 Go, extrait un sous-ensemble
python scripts/prepare_sugarbeets.py --src <dossier temporaire>/extracted --dst data/sugarbeets
python scripts/prepare_cwfid.py      --src <clone de github.com/cwfid/dataset> --dst data/cwfid
python scripts/prepare_weedmap.py    --src <Tiles/RedEdge> --dst data/weedmap

# 2. Découpages UNIQUES, partagés par tous
python scripts/make_splits.py --dataset sugarbeets --root data/sugarbeets --out splits/sugarbeets.json  # par journée
python scripts/make_splits.py --dataset cwfid      --root data/cwfid      --out splits/cwfid.json       # officiel, image 028 retirée du test
python scripts/make_splits.py --dataset weedmap    --root data/weedmap    --out splits/weedmap.json     # par carte (Sa et al.)

# 3. Statistiques des classes (tableau + diagramme en barres)
python scripts/class_stats.py --split splits/sugarbeets.json --root data/sugarbeets

# 4. Format YOLO (mêmes découpages)
python scripts/masks_to_yolo.py --dataset sugarbeets --root data/sugarbeets --split splits/sugarbeets.json --channels rgb --out data/yolo_sugarbeets_rgb
python scripts/masks_to_yolo.py --dataset sugarbeets --root data/sugarbeets --split splits/sugarbeets.json --channels rnr --out data/yolo_sugarbeets_rnr
python scripts/masks_to_yolo.py --dataset cwfid      --root data/cwfid      --split splits/cwfid.json      --channels rnr --out data/yolo_cwfid
```

## Entraîner et évaluer

```bash
# Un modèle, 3 graines (17, 42, 73), entraînement + évaluation sur le test — marche aussi pour YOLO
bash scripts/run_seeds.sh configs/sugarbeets/unet_rgb.yaml

# Généralisation : mêmes poids, testés sur CWFID sans réentraînement
python -m src.evaluate      --config configs/sugarbeets/unetpp_rnr.yaml    --seed 17 --eval-config configs/eval_cwfid.yaml
python -m src.yolo_evaluate --config configs/sugarbeets/yolo11seg_rnr.yaml --seed 17 --eval-config configs/eval_cwfid.yaml
```

Chaque entraînement écrit dans `results/<expérience>/seed<graine>/` :
`config.yaml`, `history.csv` (une ligne par époque), `best.pt` (meilleure époque sur la **validation**),
`train_time.txt`, `metrics_<dataset>.json`, `confusion_<dataset>.csv`, `predictions_<dataset>/`.

## Expériences

| # | Expérience | Configs | Priorité |
|---|---|---|---|
| E1 | Comparaison sur Sugar Beets (RGB) | `sugarbeets/{unet,unetpp,deeplab,yolo11seg}_rgb` | Obligatoire |
| E2 | Ablation U-Net : référence, +NIR, +perte pondérée, +les deux | `sugarbeets/unet_{rgb,rgbn}_{ce,wce}` | Obligatoire (on propose une modification) |
| E3 | Comparaison sur CWFID | `cwfid/{unetpp,segformer,yolo11seg}` | Obligatoire |
| E4 | Généralisation Sugar Beets → CWFID | `sugarbeets/{unetpp,yolo11seg}_rnr` + `eval_cwfid` | Obligatoire |
| E5 | WeedMap : RGB contre multispectral | `weedmap/{deeplab,segformer,unetpp}_{rgb,ms}` | Bonus |
| E6 | Robustesse (bruit, flou, luminosité) | `scripts/robustness.py` (à écrire) | Optionnel |
| E7 | Sans augmentation / basse résolution | `sugarbeets/unet_rgb_noaug`, `unet_rgb_lowres` | Optionnel |

## Règles communes (obligatoires)

1. **Même `splits/*.json` pour tout le monde.** Ne jamais le régénérer sans prévenir l'équipe.
2. **Découpage par journée** (Sugar Beets) ou **par carte** (WeedMap), jamais au hasard.
3. **Découpage avant augmentation** ; augmentation sur l'entraînement uniquement.
4. **Graines : 17, 42, 73** (101 et 137 si le temps le permet).
5. **Choix des poids et du seuil de YOLO sur la validation.** Le test ne sert qu'à l'évaluation finale.
6. On pousse le code et les CSV, **pas** les données ni les poids (`.gitignore`).
7. Chacun travaille sur sa branche (`git checkout -b unet`) et fait une pull request.

## Pièges connus

- **CWFID** : l'image 028 est dans le train ET le test du fichier officiel ; `make_splits.py` la retire du test.
- **CWFID** n'a pas de vraie couleur : canaux (Rouge, Infrarouge, Rouge). D'où `channels: rnr`.
- **YOLO11-seg** fait de la segmentation d'instances : `masks_to_yolo.py` convertit nos masques en polygones,
  et `yolo_evaluate.py` refusionne ses masques en carte sol / culture / adventice pour calculer le **même** IoU.
  Son optimiseur et ses augmentations sont ceux d'Ultralytics : à signaler dans le rapport (différence de protocole).
- **Sugar Beets** : les 11 archives (~21 Go) sont toutes nécessaires, mais on n'extrait qu'environ 1 000 images, réparties sur toutes les journées.
  À signaler dans le rapport. Masques officiels : vert = betterave, rouge = adventice.
- **WeedMap** : seulement les cartes RedEdge-M (000 à 004) ; les cartes Sequoia n'ont pas de canal bleu.
