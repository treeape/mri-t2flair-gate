"""Generate the subject split specified in section 1.5 of contract v1.0."""

import argparse
import json
from pathlib import Path

import numpy as np


def paired_case_ids(raw: Path) -> list[str]:
    metadata = json.loads((raw / "dataset.json").read_text(encoding="utf-8"))
    inventory = {}
    for folder in ("imagesTr", "labelsTr"):
        inventory[folder] = {
            path.name.removesuffix(".nii.gz")
            for path in (raw / folder).glob("*.nii.gz")
            if path.is_file() and not path.name.startswith("._")
        }
    images, labels = inventory["imagesTr"], inventory["labelsTr"]
    if images != labels:
        raise ValueError(f"Unpaired IDs: missing labels {sorted(images - labels)}, "
                         f"missing images {sorted(labels - images)}")
    training = metadata["training"]
    declared_pairs = {
        (Path(entry["image"]).as_posix(), Path(entry["label"]).as_posix())
        for entry in training
    }
    actual_pairs = {
        (f"imagesTr/{case}.nii.gz", f"labelsTr/{case}.nii.gz") for case in images
    }
    if len(images) != 484 or len(training) != 484 or metadata["numTraining"] != 484:
        raise ValueError("Contract v1.0 requires 484 distinct paired training subjects.")
    if actual_pairs != declared_pairs:
        raise ValueError("Image-label pairs on disk disagree with dataset.json.")
    return sorted(images)


def make_split(case_ids: list[str]) -> dict:
    ids = sorted(case_ids)
    rng = np.random.default_rng(42)
    perm = [ids[i] for i in rng.permutation(len(ids))]
    train, val, test = perm[:338], perm[338:411], perm[411:]
    split = {
        "version": "v1.0", "seed": 42,
        "train": train, "val": val, "test": test,
        "pilot_train": train[:40], "pilot_val": val[:10], "val_monitor": val[:20],
    }
    assert (len(train), len(val), len(test)) == (338, 73, 73)
    assert len(set(train) | set(val) | set(test)) == len(ids) == 484
    assert set(train).isdisjoint(val) and set(train).isdisjoint(test) and set(val).isdisjoint(test)
    for child, parent, size in (("pilot_train", train, 40), ("pilot_val", val, 10),
                                ("val_monitor", val, 20)):
        assert len(split[child]) == size and split[child] == parent[:size]
    return split


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True,
                        help="Extracted Task01_BrainTumour directory containing dataset.json")
    parser.add_argument("--out", type=Path, default=Path("data/split.json"))
    args = parser.parse_args()
    split = make_split(paired_case_ids(args.raw))
    contents = (json.dumps(split, indent=2) + "\n").encode("utf-8")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.exists():
        if args.out.read_bytes() != contents:
            raise ValueError(f"Existing file differs from the v1.0 split: {args.out}")
    else:
        args.out.write_bytes(contents)
    print(f"{args.out}: train 338, val 73, test 73; pilot 40/10, val_monitor 20")


if __name__ == "__main__":
    main()
