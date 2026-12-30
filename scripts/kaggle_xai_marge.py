"""Kaggle : refait Grad-CAM (marge entre classes) sur WeedMap avec les poids d'une exécution précédente,
puis rassemble tout dans resultats_final.zip (sans les poids).

    python scripts/kaggle_xai_marge.py --entree /kaggle/input --sortie /kaggle/working
"""
import argparse
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from suite import LOG, prepare, script, sh  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--entree", default="/kaggle/input")
    ap.add_argument("--sortie", default="/kaggle/working")
    a = ap.parse_args()
    old = next(iter(sorted(Path(a.entree).rglob("resultats_kaggle.zip"))), None)
    if old is None:
        raise SystemExit("resultats_kaggle.zip introuvable : ajouter la sortie de la version 1 dans Input.")
    with zipfile.ZipFile(old) as z:
        z.extractall(".")
    for f in list(Path("figures/xai").glob("xai_*")):  # premières cartes : logit seul
        if not f.stem.endswith("_logit"):
            f.rename(f.with_name(f"{f.stem}_logit{f.suffix}"))
    raw = Path("/tmp/raw")
    raw.mkdir(parents=True, exist_ok=True)
    prepare("weedmap", raw, old.parent)
    for w in sorted((old.parent / "results").glob("weedmap_*_rnr/seed17/best.pt")):
        run = Path("results") / w.parent.relative_to(old.parent / "results")
        (run / "best.pt").unlink(missing_ok=True)
        (run / "best.pt").symlink_to(w)
        script("xai", "--run", run, "--images", 20)
    out = Path(a.sortie) / "resultats_final.zip"
    out.unlink(missing_ok=True)
    sh("archive finale", ["zip", "-qr", out, "results", "figures", "splits", "-x", "*.pt"])
    print(f"{out} : {out.stat().st_size / 1e6:.0f} Mo")
    for name, ok, m in LOG:
        print("OK   " if ok else "ÉCHEC", f"{m:5.1f} min  {name}")


if __name__ == "__main__":
    main()
