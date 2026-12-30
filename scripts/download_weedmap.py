"""Télécharge les tuiles RedEdge de WeedMap (environ 640 Mo) et les extrait.

Essaie l'ancien serveur de l'ETH, puis l'archive officielle de l'ETH (doi.org/10.3929/ethz-c-000788571).
Si les deux échouent : télécharger « Tiles / RedEdge » à la main depuis
https://projects.asl.ethz.ch/datasets/weedmap-2018/ et passer le fichier avec --zip.

    python scripts/download_weedmap.py --work /content/wm_raw [--zip RedEdge.zip]
"""
import argparse
import json
import subprocess
import urllib.request
import zipfile
from pathlib import Path

OLD = "http://robotics.ethz.ch/~asl-datasets/2018-weedMap-dataset-release/Tiles/RedEdge.zip"
API = "https://www.research-collection.ethz.ch/server/api/core"
ITEM = "0a5dcd76-cc44-4fbe-9f48-d8a717c90a30"


def get(url: str) -> dict:
    req = urllib.request.Request(url, headers={"Accept": "application/json", "User-Agent": "Mozilla/5.0"})
    return json.load(urllib.request.urlopen(req, timeout=60))


def candidates():
    yield OLD
    files = []
    for b in get(f"{API}/items/{ITEM}/bundles?size=100")["_embedded"]["bundles"]:
        if b["name"] == "ORIGINAL":
            files += get(f"{API}/bundles/{b['uuid']}/bitstreams?size=100")["_embedded"]["bitstreams"]
    for f in files:
        print("  archive ETH :", f["name"], f"{f['sizeBytes'] / 1e6:.0f} Mo")
    tiles = [f for f in files if "rededge" in f["name"].lower() and f["name"].lower().endswith(".zip")]
    for f in sorted(tiles, key=lambda f: ("tile" not in f["name"].lower(), f["sizeBytes"])):
        yield f"{API}/bitstreams/{f['uuid']}/content"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--zip", help="archive déjà téléchargée à la main")
    a = ap.parse_args()
    work = Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    target = Path(a.zip) if a.zip else work / "RedEdge.zip"
    if not a.zip:
        try:
            for url in candidates():
                print("Téléchargement :", url, flush=True)
                r = subprocess.run(["wget", "-nv", "--tries=2", "--timeout=30", "-U", "Mozilla/5.0", url, "-O", str(target)])
                if r.returncode == 0 and zipfile.is_zipfile(target):
                    break
            else:
                raise OSError("aucun lien ne fonctionne")
        except (OSError, KeyError, ValueError) as e:
            raise SystemExit(f"Téléchargement impossible ({e}). Voir l'aide en haut de ce script pour le faire à la main.")
    out = work / "extracted"
    with zipfile.ZipFile(target) as z:
        z.extractall(out)
    for inner in list(out.rglob("*.zip")):  # une archive par carte
        if "__MACOSX" not in inner.parts:
            with zipfile.ZipFile(inner) as z:
                z.extractall(inner.with_suffix(""))
    print("Extrait dans", out)


if __name__ == "__main__":
    main()
