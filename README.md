# Segmentation cultures / adventices : entraîner sur Sugar Beets et WeedMap, tester sur CWFID

Segmentation sémantique à 3 classes (0 = sol, 1 = culture, 2 = adventice).
**Question :** un modèle entraîné sur des betteraves reconnaît-il encore cultures et adventices sur un autre dataset (carottes), sans réentraînement ?

## Le plan en 3 étapes

| Étape | Dataset | Rôle | Modèles | Notebook |
|---|---|---|---|---|
| **1** | **Sugar Beets 2016** (robot) | **Entraînement principal** + ablation de U-Net | U-Net, U-Net++, DeepLabV3+, YOLO11-seg | [`1_sugarbeets.ipynb`](https://colab.research.google.com/github/Mariasrh/CV_project/blob/main/notebooks/1_sugarbeets.ipynb) |
| **2** | **WeedMap** (drone) | **Entraînement** | U-Net++, DeepLabV3+, SegFormer-B0 | [`2_weedmap.ipynb`](https://colab.research.google.com/github/Mariasrh/CV_project/blob/main/notebooks/2_weedmap.ipynb) |
| **3** | **CWFID** (carottes, 60 images) | **Test seulement**, sans réentraînement ; puis XAI | tous les modèles des étapes 1 et 2 (XAI : sauf YOLO) | [`3_test_cwfid_xai.ipynb`](https://colab.research.google.com/github/Mariasrh/CV_project/blob/main/notebooks/3_test_cwfid_xai.ipynb) |

Compléments : [`4_kaggle_graines_weedmap.ipynb`](notebooks/4_kaggle_graines_weedmap.ipynb) (Kaggle, 2 GPU : WeedMap, graines 42 et 73, robustesse, analyses)
et [`5_colab_sans_gpu.ipynb`](notebooks/5_colab_sans_gpu.ipynb) (CWFID, Grad-CAM et analyses à partir des poids sauvegardés). Tous deux appellent `scripts/suite.py`.

Chaque notebook se lance avec « Tout exécuter » sur un GPU, sauvegarde sur Google Drive et reprend après une coupure.
Le suivi des exigences du guide est dans [`docs/GUIDE.md`](docs/GUIDE.md).

**Pourquoi les canaux (Rouge, NIR, Rouge) ?** Les images CWFID ne contiennent que le rouge et le proche infrarouge.
Pour tester **les mêmes poids** sur CWFID, les modèles des étapes 1 et 2 sont entraînés avec ces canaux (configurations `*_rnr`).
L'ablation de U-Net garde le RGB comme référence.
Ces images sont aussi **normalisées une par une** (`standardize` dans `src/datasets.py`), car l'exposition diffère beaucoup d'un dataset à l'autre.

## Résultats (moyenne ± écart-type, graines 17, 42 et 73)

| Entraîné sur | Modèle | mIoU, même dataset | mIoU, CWFID sans réentraînement | IoU culture sur CWFID |
|---|---|---|---|---|
| Sugar Beets | YOLO11n-seg | **0,725 ± 0,012** | 0,515 ± 0,015 | **0,117** |
| Sugar Beets | U-Net++ | 0,719 ± 0,007 | 0,477 ± 0,022 | 0,094 |
| Sugar Beets | U-Net | 0,708 ± 0,005 | 0,469 ± 0,003 | 0,074 |
| Sugar Beets | DeepLabV3+ | 0,686 ± 0,027 | 0,473 ± 0,009 | 0,070 |
| WeedMap | U-Net++ | **0,772 ± 0,007** | 0,536 ± 0,007 | 0,001 |
| WeedMap | SegFormer-B0 | 0,744 ± 0,008 | 0,542 ± 0,007 | 0,000 |
| WeedMap | DeepLabV3+ | 0,691 ± 0,004 | 0,546 ± 0,001 | 0,000 |

Sur CWFID, les modèles séparent encore les plantes du sol (IoU plante de 0,76 à 0,84) mais ne reconnaissent pas la carotte comme une culture.
Détail : `figures/bilan/`.

**Tous les scores (Dice, IoU, précision, rappel, matrices de confusion, entraînements) : [`results/RESULTATS.md`](results/RESULTATS.md).**

## Tester le projet (membres du groupe)

Le plus simple : ouvrir [`6_tester_le_projet.ipynb`](https://colab.research.google.com/github/Mariasrh/CV_project/blob/main/notebooks/6_tester_le_projet.ipynb) dans Colab et l'exécuter.

```bash
pip install -r requirements.txt
python scripts/verifier.py                    # recalcule tous les scores publiés, sans GPU ni poids
python scripts/tester.py --poids poids        # teste sur CWFID le modèle YOLO fourni (mIoU attendu : 0,501)
```

Dans `results/<expérience>/seed<graine>/` : réglages (`config.yaml`), historique de l'entraînement (`history.csv`), scores (`metrics_*.json`)
et matrices de confusion (`confusion_*.csv`, lignes = classes réelles, colonnes = prédictions).
Seul le modèle YOLO11n-seg (Sugar Beets, graine 17, 6 Mo) est fourni, dans `poids/`. Les autres poids et les données sont trop lourds pour le dépôt : les données se téléchargent avec les commandes plus bas.

## Organisation du dépôt

```
configs/sugarbeets/   étape 1 : 4 modèles
configs/ablation/     étape 1 : U-Net RGB, + NIR, + perte pondérée et Dice, + les deux
configs/weedmap/      étape 2 : 3 modèles
configs/test_cwfid.yaml   étape 3 : dataset de test
configs/optionnel/    si le temps le permet : RGB, multispectral, CWFID entraîné directement, basse résolution, sans augmentation
notebooks/            un notebook par étape
scripts/              données, lancement des expériences, figures, généralisation, XAI
src/                  chargement, modèles, pertes, métriques, entraînement, évaluation
splits/               identifiants des images de chaque ensemble
poids/                modèle YOLO11n-seg prêt à tester
results/, figures/    résultats légers (CSV, JSON, figures), sans les poids
```

## Commandes (ce que font les notebooks)

```bash
pip install -r requirements.txt

# Étape 1
python scripts/download_sugarbeets.py --work <tmp> --max-images 1000     # 11 archives, ~21 Go, extrait un sous-ensemble
python scripts/prepare_sugarbeets.py  --src <tmp>/extracted --dst data/sugarbeets
python scripts/make_splits.py  --dataset sugarbeets --root data/sugarbeets --out splits/sugarbeets.json
python scripts/class_stats.py  --split splits/sugarbeets.json --root data/sugarbeets --out results/class_stats_sugarbeets
python scripts/masks_to_yolo.py --dataset sugarbeets --root data/sugarbeets --split splits/sugarbeets.json --channels rnr --out data/yolo_sugarbeets_rnr
python scripts/run_queue.py --save <sauvegarde> --seeds 17 42 73 configs/sugarbeets/*.yaml configs/ablation/*.yaml

# Étape 2
python scripts/download_weedmap.py --work <tmp>
python scripts/prepare_weedmap.py  --src <tmp>/extracted --dst data/weedmap
python scripts/make_splits.py --dataset weedmap --root data/weedmap --out splits/weedmap.json
python scripts/run_queue.py --save <sauvegarde> --seeds 17 42 73 configs/weedmap/*.yaml

# Étape 3
python scripts/prepare_cwfid.py --src <clone de github.com/cwfid/dataset> --dst data/cwfid
python scripts/generalisation.py
python scripts/xai.py --run results/sugarbeets_unet_rnr/seed17

# Bilan : moyennes et figures sur les 3 graines (sans GPU, à partir de results/)
python scripts/bilan_graines.py
```

Chaque expérience écrit dans `results/<expérience>/seed<graine>/` : `config.yaml`, `history.csv` (pertes et mIoU par époque),
`best.pt` (meilleure époque sur la validation), `train_time.txt`, `metrics_<dataset>.json`, `confusion_<dataset>.csv`, `predictions_<dataset>/`.

## Règles

1. **CWFID ne sert jamais à l'entraînement ni au réglage** dans le plan principal.
2. Découpage **par journée** (Sugar Beets) et **par carte** (WeedMap), avant l'augmentation. Même `splits/*.json` pour tous les modèles.
3. Époque et seuils choisis sur la **validation** ; le test sert uniquement à l'évaluation finale.
4. Graines : 17, 42, 73. Indiquer dans le rapport le nombre réellement lancé.
5. On ne met sur GitHub ni les données ni les poids lourds (seul YOLO, 6 Mo, est fourni pour les tests).

## Pièges connus

- **Sugar Beets** : les adventices sont très rares (0,3 % des pixels du train) et surtout présentes le 23 mai ; les 3 journées de test sont fixées à la main dans `make_splits.py` pour couvrir toute la saison.
- **WeedMap** : dans les masques « iMap », la culture est codée 10000 et non 1 ; `prepare_weedmap.py` lit donc les masques en couleur.
- **WeedMap → CWFID** : vue de drone (~1 cm par pixel) contre vue rapprochée au sol ; une forte baisse est attendue et doit être discutée.
- **Lire le mIoU** : un modèle qui prédit « sol » partout obtient déjà environ 0,31 sur CWFID (92,6 % de sol). Toujours donner l'IoU par classe.
- **CWFID** : l'image 028 est dans le train ET le test officiels ; elle est retirée du test.
- **YOLO11-seg** : segmentation d'instances, refusionnée en carte de classes pour calculer le même IoU. Optimisation et augmentations propres à Ultralytics : à signaler.
- **Sugar Beets** : sous-ensemble d'environ 1 000 images réparties sur toutes les journées, à signaler face aux articles qui utilisent d'autres sous-ensembles.
