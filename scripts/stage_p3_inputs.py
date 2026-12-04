"""Build a P3 input archive from the verified proc_v1 training and validation subjects."""

import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path, PurePosixPath
import tarfile

import numpy as np

from src.data.dataset import VOLUME_SHAPE, p3_cohorts


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def stage(archive: Path, output: Path, split_file: Path, checksums: Path) -> dict:
    expected = next((
        tokens[0] for line in checksums.read_text().splitlines()
        if (tokens := line.split())[1:] == ["proc_v1.tar"]
    ), None)
    source_hash = sha256(archive)
    if source_hash != expected:
        raise ValueError("proc_v1.tar SHA-256 differs from the project checksum")
    if archive.resolve() == output.resolve():
        raise ValueError("Choose a separate output path")
    train, monitor, val = p3_cohorts(split_file)
    data_members = {f"proc/{case}.npz": case for case in train + val}
    meta_members = {f"proc/meta/{case}.json" for case in train + val}
    wanted = data_members.keys() | meta_members
    train_set = set(train)
    seen = set()
    slice_counts = {}
    minimum_brain = 0.05 * VOLUME_SHAPE[1] * VOLUME_SHAPE[2]
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_suffix(".tar.part")
    with tarfile.open(archive) as source, tarfile.open(partial, "w") as target:
        for member in source:
            name = PurePosixPath(member.name).as_posix()
            if name not in wanted:
                continue
            if not member.isfile() or name in seen:
                raise ValueError(f"Duplicate or irregular tar member: {name}")
            with source.extractfile(member) as stream:
                payload = stream.read()
            case = data_members.get(name)
            if case in train_set:
                with np.load(BytesIO(payload), allow_pickle=False) as arrays:
                    brain = arrays["brain"]
                if brain.shape != VOLUME_SHAPE or brain.dtype != np.uint8 or brain.max() > 1:
                    raise ValueError(f"Invalid brain mask for {case}")
                count = int(np.count_nonzero(np.count_nonzero(brain, axis=(1, 2)) >= minimum_brain))
                if not count:
                    raise ValueError(f"No eligible slices for {case}")
                slice_counts[case] = count
            if name in meta_members and json.loads(payload).get("preprocess_version") != "proc_v1":
                raise ValueError(f"Invalid preprocessing version for {name}")
            entry = tarfile.TarInfo(name)
            entry.size = len(payload)
            target.addfile(entry, BytesIO(payload))
            seen.add(name)
        if seen != wanted:
            raise ValueError(f"Missing P3 members: {sorted(wanted - seen)}")
        manifest = {
            "proc_v1_tar_sha256": source_hash,
            "split_sha256": sha256(split_file),
            "train_cases": list(train),
            "monitor_cases": list(monitor),
            "val_cases": list(val),
            "train_eligible_slices": sum(slice_counts.values()),
            "val_slices": len(val) * VOLUME_SHAPE[0],
        }
        data = (json.dumps(manifest, indent=2) + "\n").encode()
        entry = tarfile.TarInfo("p3_inputs.json")
        entry.size = len(data)
        target.addfile(entry, BytesIO(data))
    partial.replace(output)
    checksum = sha256(output)
    output.with_suffix(".tar.sha256").write_text(f"{checksum}  {output.name}\n", encoding="utf-8")
    print(f"{output.name}: {len(train)} train, {len(val)} val, {manifest['train_eligible_slices']} train slices")
    print(f"SHA-256 {checksum}; {output.stat().st_size} bytes")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--split_json", type=Path, default=Path("data/split.json"))
    parser.add_argument("--checksums", type=Path, default=Path("data/checksums.txt"))
    args = parser.parse_args()
    stage(args.archive, args.output, args.split_json, args.checksums)


if __name__ == "__main__":
    main()
