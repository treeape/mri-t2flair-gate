"""Independently verify the raw MSD archive and the v1.0 split against B's records."""

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import sys
import tarfile

import numpy as np


ARCHIVE_NAME = "Task01_BrainTumour.tar"
DATASET_NAME = "Task01_BrainTumour"
CASE_COUNT = 484


def inspect_archive(archive_path: Path) -> tuple[dict, set[str]]:
    cases = {"imagesTr": set(), "labelsTr": set()}
    metadata = None
    with tarfile.open(archive_path, "r:") as archive:
        for member in archive:
            path = PurePosixPath(member.name)
            if not member.isfile() or path.name.startswith("._"):
                continue
            parts = path.parts[1:] if path.parts[:1] == (DATASET_NAME,) else path.parts
            if parts == ("dataset.json",):
                if metadata is not None:
                    raise ValueError("Duplicate dataset.json.")
                with archive.extractfile(member) as source:
                    metadata = json.load(source)
                continue
            if len(parts) == 2 and parts[0] in cases and path.name.endswith(".nii.gz"):
                case_id = path.name.removesuffix(".nii.gz")
                group = cases[parts[0]]
                if case_id in group:
                    raise ValueError(f"Duplicate case in {parts[0]}: {case_id}")
                group.add(case_id)

    image_ids, label_ids = cases["imagesTr"], cases["labelsTr"]
    if len(image_ids) != CASE_COUNT or image_ids != label_ids:
        raise ValueError(
            f"Expected {CASE_COUNT} paired cases. "
            f"imagesTr={len(image_ids)}, labelsTr={len(label_ids)}, "
            f"paired={len(image_ids & label_ids)}."
        )
    if not isinstance(metadata, dict) or metadata.get("numTraining") != CASE_COUNT:
        raise ValueError(f"dataset.json must describe {CASE_COUNT} training cases.")
    for field in ("modality", "labels"):
        mapping = metadata.get(field)
        if not isinstance(mapping, dict) or set(mapping) != {"0", "1", "2", "3"}:
            raise ValueError(f"dataset.json has an unexpected {field} mapping: {mapping!r}")
    return metadata, image_ids


def sha256(archive_path: Path) -> str:
    digest = hashlib.sha256()
    with archive_path.open("rb") as source:
        while chunk := source.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def regenerate_split(case_ids: set[str]) -> dict:
    ids = sorted(case_ids)
    rng = np.random.default_rng(42)
    perm = [ids[i] for i in rng.permutation(len(ids))]
    train, val, test = perm[:338], perm[338:411], perm[411:]
    return {
        "version": "v1.0",
        "seed": 42,
        "train": train,
        "val": val,
        "test": test,
        "pilot_train": train[:40],
        "pilot_val": val[:10],
        "val_monitor": val[:20],
    }


def compare_checksums(path: Path, local_digest: str) -> None:
    expected = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        gnu = re.fullmatch(r"([0-9a-f]{64})\s+\*?(.+)", line.strip(), re.IGNORECASE)
        bsd = re.fullmatch(r"SHA256\s*\((.+)\)\s*=\s*([0-9a-f]{64})", line.strip(), re.IGNORECASE)
        if gnu:
            digest, filename = gnu.groups()
        elif bsd:
            filename, digest = bsd.groups()
        else:
            continue
        if PurePosixPath(filename).name == ARCHIVE_NAME:
            expected.add(digest.lower())
    if len(expected) != 1:
        raise ValueError(f"Expected one unambiguous SHA-256 digest for {ARCHIVE_NAME}.")
    if local_digest not in expected:
        raise ValueError(f"SHA-256 mismatch. A={local_digest}, B={expected.pop()}.")


def compare_split(path: Path, local_split: dict) -> None:
    partner_split = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(partner_split, dict):
        raise ValueError("split.json must contain an object.")
    fields = sorted(set(local_split) | set(partner_split))
    differences = [field for field in fields if local_split.get(field) != partner_split.get(field)]
    if differences:
        raise ValueError("Fields differ from the independently generated split: " + ", ".join(differences))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--checksums", type=Path, default=Path("data/checksums.txt"))
    parser.add_argument("--split", type=Path, default=Path("data/split.json"))
    args = parser.parse_args()

    try:
        metadata, case_ids = inspect_archive(args.archive)
        local_digest = sha256(args.archive)
    except (OSError, ValueError, tarfile.TarError) as error:
        print(f"Archive verification failed: {error}", file=sys.stderr)
        return 1

    local_split = regenerate_split(case_ids)
    print(
        json.dumps(
            {
                "archive": args.archive.name,
                "sha256": local_digest,
                "imagesTr": len(case_ids),
                "labelsTr": len(case_ids),
                "modality": metadata["modality"],
                "labels": metadata["labels"],
                "numpy": np.__version__,
                "split_counts": {
                    name: len(ids) for name, ids in local_split.items() if isinstance(ids, list)
                },
            },
            ensure_ascii=False,
            indent=2,
        )
    )

    status = 0
    for path, verify, value in (
        (args.checksums, compare_checksums, local_digest),
        (args.split, compare_split, local_split),
    ):
        try:
            verify(path, value)
        except FileNotFoundError:
            print(f"PENDING: {path} from member B.")
            if status == 0:
                status = 2
        except (OSError, ValueError) as error:
            print(f"FAIL: {path}: {error}")
            status = 1
        else:
            print(f"MATCH: {path}")
    return status


if __name__ == "__main__":
    sys.exit(main())
