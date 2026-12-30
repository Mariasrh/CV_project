"""Crée le découpage UNIQUE partagé par toute l'équipe (splits/<dataset>.json).

Sugar Beets : découpage PAR JOURNÉE (date au début du nom : 2016-05-23__<nom>), 3 journées de validation et 3 de test
    réparties sur la saison ; environ 67 / 16 / 18 % des images. Une journée n'est jamais dans deux ensembles.
WeedMap : découpage PAR CARTE, comme Sa et al. 2018 : train = 000, 001, 002 ; val = 004 ; test = 003.
CWFID : fichier officiel train_test_split.yaml ; l'image 28, présente dans train ET test,
    est retirée du test. 15 % du train sert de validation.

    python scripts/make_splits.py --dataset sugarbeets --root data/sugarbeets --out splits/sugarbeets.json
    python scripts/make_splits.py --dataset cwfid --root data/cwfid --out splits/cwfid.json
    python scripts/make_splits.py --dataset weedmap --root data/weedmap --out splits/weedmap.json
"""
import argparse
import json
import random
from pathlib import Path

import yaml


# Journées choisies pour couvrir tous les stades de croissance (début, milieu, fin de saison) dans chaque ensemble.
# Le 23 mai, qui contient l'essentiel des pixels d'adventices, reste dans le train.
SB_VAL = ("2016-04-29", "2016-05-09", "2016-05-18")
SB_TEST = ("2016-04-27", "2016-05-10", "2016-05-17")


def sugarbeets_split(root: Path, val=SB_VAL, test=SB_TEST) -> dict:
    ids = sorted(p.stem for p in (root / "masks").glob("*.png"))
    day = lambda s: s.split("__")[0]
    split = {"train": [i for i in ids if day(i) not in val + test],
             "val": [i for i in ids if day(i) in val], "test": [i for i in ids if day(i) in test]}
    split["days"] = {k: sorted({day(i) for i in v}) for k, v in split.items()}
    return split


def cwfid_split(root: Path, val_ratio=0.15, seed=0) -> dict:
    off = yaml.safe_load((root / "train_test_split.yaml").read_text())
    fmt = lambda i: f"{int(i):03d}"
    train = [fmt(i) for i in off["train"]]
    test = [fmt(i) for i in off["test"] if fmt(i) not in train]  # retire l'image 028 (doublon)
    removed = sorted(set(fmt(i) for i in off["test"]) - set(test))
    rng = random.Random(seed)
    val = sorted(rng.sample(train, max(1, round(len(train) * val_ratio))))
    train = [t for t in train if t not in val]
    return {"train": train, "val": val, "test": test, "removed_from_test": removed}


def weedmap_split(root: Path, train=("000", "001", "002"), val=("004",), test=("003",)) -> dict:
    ids = sorted(p.stem for p in (root / "masks").glob("*.png"))
    pick = lambda maps: [i for i in ids if i.split("_")[0] in maps]
    return {"train": pick(train), "val": pick(val), "test": pick(test),
            "maps": {"train": list(train), "val": list(val), "test": list(test)}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["sugarbeets", "cwfid", "weedmap"], required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    root = Path(args.root)
    split = {"sugarbeets": sugarbeets_split, "cwfid": cwfid_split, "weedmap": weedmap_split}[args.dataset](root)
    # Vérification : aucun identifiant dans deux ensembles
    sets = {k: set(split[k]) for k in ("train", "val", "test")}
    assert not (sets["train"] & sets["val"] or sets["train"] & sets["test"] or sets["val"] & sets["test"]), "fuite entre ensembles"
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(split, indent=1))
    print({k: len(v) for k, v in split.items() if isinstance(v, list)})


if __name__ == "__main__":
    main()
