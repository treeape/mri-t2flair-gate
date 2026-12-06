"""Extract the T2w input and brain mask for each frozen P4 test case."""

import argparse
from io import BytesIO
import json
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory

import numpy as np

from scripts.stage_p3_inputs import sha256
from src.data.dataset import VOLUME_SHAPE
from src.infer.export_preds import frozen_test_plan


def stage(archive: Path, output: Path, split: Path, config: Path, checksums: Path) -> None:
    approved, cases, provenance = frozen_test_plan(split, config)
    expected = next((
        line.split()[0] for line in checksums.read_text().splitlines()
        if line.split()[1:] == ["proc_v1.tar"]
    ), None)
    source_sha = sha256(archive)
    if source_sha != expected:
        raise ValueError("proc_v1.tar SHA-256 differs from the project checksum")
    output.parent.mkdir(parents=True, exist_ok=True)
    wanted = {f"proc/{case}.npz" for case in cases}
    with TemporaryDirectory(prefix="p4-inputs-", dir=output.parent) as temporary:
        target = Path(temporary) / output.name
        proc = target / "proc"
        proc.mkdir(parents=True)
        seen = set()
        with tarfile.open(archive, "r:") as tar:
            for entry in tar:
                if entry.name not in wanted:
                    continue
                if not entry.isfile() or entry.name in seen:
                    raise ValueError(f"Unexpected test tar member: {entry.name}")
                with tar.extractfile(entry) as stream:
                    data = stream.read()
                with np.load(BytesIO(data), allow_pickle=False) as arrays:
                    t2, brain = arrays["t2"], arrays["brain"]
                if (
                    t2.dtype != np.float16 or t2.shape != VOLUME_SHAPE or not np.isfinite(t2).all()
                    or brain.dtype != np.uint8 or brain.shape != VOLUME_SHAPE or brain.max() != 1
                ):
                    raise ValueError(f"Invalid T2w input or brain mask: {entry.name}")
                np.savez_compressed(target / entry.name, t2=t2, brain=brain)
                seen.add(entry.name)
        if seen != wanted:
            raise ValueError(f"Missing {len(wanted - seen)} test subjects in proc_v1.tar")
        manifest = {
            **provenance,
            "proc_v1_tar_sha256": source_sha,
            "split_sha256": approved["split_sha256"],
            "split": "test",
            "cases": list(cases),
        }
        (target / "p4_inputs.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        target.rename(output)
    print(f"Staged {len(cases)} frozen test subjects with T2w and brain masks.", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--split", type=Path, default=Path("data/split.json"))
    parser.add_argument("--config", type=Path, default=Path("configs/eval_frozen.yaml"))
    parser.add_argument("--checksums", type=Path, default=Path("data/checksums.txt"))
    stage(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
