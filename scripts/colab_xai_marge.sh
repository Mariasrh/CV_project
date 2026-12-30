#!/bin/bash
# Refait Grad-CAM avec la marge entre classes (les cartes du logit seul sont gardées avec le suffixe _logit),
# puis prépare une archive légère : figures et tableaux, sans poids ni prédictions image par image.
SAVE="${1:-/content/drive/MyDrive/CV_project}"
cd figures/xai && for f in xai_*seed17.csv xai_*seed17.png; do [ -f "$f" ] && mv -n "$f" "${f%.*}_logit.${f##*.}"; done; cd ../..
for m in unet unetpp deeplab; do python scripts/xai.py --run results/sugarbeets_${m}_rnr/seed17 --images 20 || echo "ÉCHEC $m"; done
rm -f resultats_legers.zip
zip -qr resultats_legers.zip figures $(find results -type f \( -name "*.csv" -o -name "*.json" -o -name "*.txt" -o -name "config.yaml" \)) splits
cp resultats_legers.zip "$SAVE"/ && ls -lh "$SAVE"/*.zip
for f in results/*/seed17/metrics_cwfid.json; do echo "$f"; cat "$f"; echo; done
echo "##### FIN"
