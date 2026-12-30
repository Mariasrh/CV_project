#!/usr/bin/env bash
# Entraîne puis évalue un modèle avec les graines communes de l'équipe.
#   bash scripts/run_seeds.sh configs/sugarbeets/unet_rnr.yaml
#   SEEDS="17 42 73 101 137" bash scripts/run_seeds.sh configs/weedmap/segformer_rnr.yaml
set -euo pipefail
CONFIG="$1"
SEEDS="${SEEDS:-17 42 73}"
if grep -q "^model: yolo" "$CONFIG"; then TRAIN=src.yolo_train; EVAL=src.yolo_evaluate; else TRAIN=src.train; EVAL=src.evaluate; fi
for SEED in $SEEDS; do
  echo "=== $CONFIG — graine $SEED ==="
  python -m "$TRAIN" --config "$CONFIG" --seed "$SEED"
  python -m "$EVAL" --config "$CONFIG" --seed "$SEED"
done
