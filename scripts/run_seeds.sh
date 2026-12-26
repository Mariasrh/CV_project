#!/usr/bin/env bash
# Entraîne puis évalue un modèle avec les graines communes de l'équipe.
#   bash scripts/run_seeds.sh configs/unet_rgb.yaml
set -euo pipefail
CONFIG="$1"
SEEDS="${SEEDS:-17 42 73}"
for SEED in $SEEDS; do
  echo "=== $CONFIG — graine $SEED ==="
  python -m src.train --config "$CONFIG" --seed "$SEED"
  python -m src.evaluate --config "$CONFIG" --seed "$SEED"
done
