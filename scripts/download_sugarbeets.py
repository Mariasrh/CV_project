"""Télécharge Sugar Beets 2016 (site officiel de Bonn) et n'extrait qu'un sous-ensemble d'images.

Les annotations culture / adventice sont publiées en 11 archives .rar (environ 21 Go, CC BY-SA 4.0).
Il faut toutes les archives, mais on n'extrait que les images choisies : rgb, nir et masque colorCleaned.
Les images sont prises à intervalle régulier dans chaque journée, en proportion de sa taille :
on évite ainsi les images voisines presque identiques. Le choix est déterministe.

    python scripts/download_sugarbeets.py --work /content/sb_raw --max-images 1000
    python scripts/prepare_sugarbeets.py --src /content/sb_raw/extracted --dst data/sugarbeets
"""
import argparse
import shutil
import subprocess
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath

import numpy as np

URL = "https://www.ipb.uni-bonn.de/datasets_IJRR2017/annotations/cropweed"
PARTS = [f"ijrr_sugarbeets_2016_annotations.part{i:02d}.rar" for i in range(1, 12)]
MASKS, RGB, NIR = "annotations/dlp/colorCleaned", "images/rgb", "images/nir"


def download(name: str, work: Path) -> None:
    if (work / f"{name}.ok").exists():
        return
    # -c : reprend un téléchargement interrompu
    subprocess.run(["wget", "-c", "-nv", "--tries=20", "--timeout=60", f"{URL}/{name}", "-O", str(work / name)], check=True)
    (work / f"{name}.ok").touch()


def choose(names: list[str], max_images: int) -> list[str]:
    """Renvoie les fichiers à extraire (masque + rgb + nir) pour au plus ~max_images images."""
    present, by_folder = set(names), defaultdict(list)
    for n in sorted(present):  # un fichier à cheval sur deux archives apparaît deux fois
        if f"/{MASKS}/" in n and n.endswith(".png"):
            rgb, nir = n.replace(MASKS, RGB), n.replace(MASKS, NIR)
            if rgb in present and nir in present:
                by_folder[PurePosixPath(n).parts[-5]].append((n, rgb, nir))
    total = sum(map(len, by_folder.values()))
    if not total:
        raise SystemExit("Aucune image annotée trouvée : l'organisation des archives a changé.")
    print(f"{total} images annotées complètes, {len(by_folder)} dossiers")
    chosen = []
    for folder, items in sorted(by_folder.items()):
        k = len(items) if max_images <= 0 else min(len(items), max(5, round(max_images * len(items) / total)))
        idx = np.unique(np.linspace(0, len(items) - 1, k).round().astype(int))
        print(f"  {folder}: {len(idx)} / {len(items)}")
        chosen += [f for i in idx for f in items[i]]
    return chosen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True, help="dossier temporaire (prévoir ~30 Go libres)")
    ap.add_argument("--max-images", type=int, default=1000, help="0 = tout le dataset")
    ap.add_argument("--keep-archives", action="store_true")
    a = ap.parse_args()
    if not shutil.which("unrar"):
        raise SystemExit("unrar manque : apt-get install -y unrar")
    work = Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(3) as ex:
        list(ex.map(lambda n: download(n, work), PARTS))
    first = str(work / PARTS[0])
    listing = subprocess.run(["unrar", "lb", "-v", first], check=True, capture_output=True, text=True).stdout
    files = choose([l.strip().replace("\\", "/") for l in listing.splitlines() if l.strip()], a.max_images)
    lst = work / "a_extraire.txt"
    lst.write_text("\n".join(files) + "\n")
    out = work / "extracted"
    out.mkdir(exist_ok=True)
    subprocess.run(["unrar", "x", "-idq", "-o+", first, f"@{lst}", f"{out}/"], check=True)
    missing = [f for f in files if not (out / f).exists()]
    if missing:
        raise SystemExit(f"{len(missing)} fichiers non extraits, par exemple {missing[0]}")
    if not a.keep_archives:
        for n in PARTS:
            (work / n).unlink(missing_ok=True)
            (work / f"{n}.ok").unlink(missing_ok=True)
    print(f"Extraction terminée : {len(files) // 3} images dans {out}")


if __name__ == "__main__":
    main()
