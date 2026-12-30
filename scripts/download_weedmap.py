"""Télécharge WeedMap (archive officielle ETH, Tiles.zip, 2,3 Go) et extrait les 5 cartes RedEdge-M.

Source : https://doi.org/10.3929/ethz-c-000788571 (licence BSD 2 clauses, fichier LICENSE.txt de l'archive).
Si le téléchargement échoue : prendre Tiles.zip à la main sur cette page et le passer avec --zip.

    python scripts/download_weedmap.py --work /content/wm_raw [--zip Tiles.zip]
"""
import argparse
import hashlib
import subprocess
import zipfile
from pathlib import Path

URL = "https://www.research-collection.ethz.ch/server/api/core/bitstreams/3f3f5565-f89c-4dbf-b074-b695fc8121d5/content"
MD5 = "080e6ef875c2ce8f0dcb179e64dd6889"
MAPS = ["000", "001", "002", "003", "004"]


def md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 22):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--zip", help="Tiles.zip déjà téléchargé à la main")
    a = ap.parse_args()
    work = Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    target = Path(a.zip) if a.zip else work / "Tiles.zip"
    if not a.zip and not (target.exists() and md5(target) == MD5):
        r = subprocess.run(["wget", "-nv", "--tries=5", "--timeout=60", "-U", "Mozilla/5.0", URL, "-O", str(target)])
        if r.returncode or md5(target) != MD5:
            raise SystemExit("Téléchargement impossible ou incomplet. Voir l'aide en haut de ce script pour le faire à la main.")
    out = work / "extracted"
    out.mkdir(exist_ok=True)
    with zipfile.ZipFile(target) as z:
        for m in MAPS:  # l'archive contient une archive par carte
            inner = z.extract(f"Tiles/RedEdge/{m}.zip", work)
            with zipfile.ZipFile(inner) as zi:
                zi.extractall(out, [n for n in zi.namelist() if "__MACOSX" not in n])
            Path(inner).unlink()
    print("Extrait dans", out)


if __name__ == "__main__":
    main()
