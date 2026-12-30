"""Enchaîne les étapes 2 et 3 dans une session Colab déjà ouverte (utile si un second GPU est refusé).

Dans une cellule Colab, depuis le dossier CV_project :
    %run -i scripts/colab_suite.py
Exécute les cellules de code des notebooks 2 puis 3, dans l'ordre, et s'arrête à la première erreur.
"""
import json
from pathlib import Path

from IPython import get_ipython

ip = get_ipython()
for name in ("2_weedmap", "3_test_cwfid_xai"):
    cells = json.loads(Path(f"/content/CV_project/notebooks/{name}.ipynb").read_text())["cells"]
    for i, cell in enumerate(c for c in cells if c["cell_type"] == "code"):
        print(f"##### {name} : cellule {i}", flush=True)
        if not ip.run_cell("".join(cell["source"])).success:
            raise SystemExit(f"Arrêt : erreur dans {name}, cellule {i}")
print("##### ÉTAPES 2 ET 3 TERMINÉES")
