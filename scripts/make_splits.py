"""Crée le découpage UNIQUE partagé par toute l'équipe (splits/<dataset>.json).

Sugar Beets : découpage PAR JOURNÉE d'enregistrement (la date est lue dans le nom de fichier,
    ex. 2016-05-23__<nom> -> 2016-05-23), ~70/15/15 en nombre d'images. Les images sans date
    (dossier CKA_weeds) vont toujours dans le train.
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
import re
from collections import defaultdict
from pathlib import Path

import yaml


def sugarbeets_split(root: Path, ratios=(0.70, 0.15, 0.15), seed=0) -> dict:
    ids = sorted(p.stem for p in (root / "masks").glob("*.png"))
    by_day = defaultdict(list)
    for sid in ids:
        m = re.search(r"(\d{4}-\d{2}-\d{2})", sid)
        by_day[m.group(1) if m else "unknown"].append(sid)
    undated = by_day.pop("unknown", [])
    days = sorted(by_day)
    random.Random(seed).shuffle(days)
    total, split, filled = len(ids), {"train": [], "val": [], "test": []}, {"train": 0, "val": 0, "test": 0}
    split["train"] += undated
    filled["train"] += len(undated)
    targets = dict(zip(["train", "val", "test"], ratios))
    for day in days:  # on remplit l'ensemble le plus en retard sur sa cible, journée entière par journée entière
        name = min(targets, key=lambda k: filled[k] / total - targets[k])
        split[name] += by_day[day]
        filled[name] += len(by_day[day])
    split["days"] = {k: sorted({re.search(r"(\d{4}-\d{2}-\d{2})", s).group(1) for s in v if re.search(r"\d{4}-\d{2}-\d{2}", s)})
                     for k, v in split.items() if k in targets}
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
