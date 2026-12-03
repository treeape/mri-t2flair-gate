"""Validate the cases as read from disk and package proc_v1 for A."""

import argparse
import csv
import hashlib
import json
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


def validate(proc, case, norm):
    archive = proc / f"{case}.npz"
    description = proc / "meta" / f"{case}.json"
    meta = json.loads(description.read_text("utf-8"))
    if (
        meta["preprocess_version"] != "proc_v1"
        or meta["case_id"] != case
        or meta["axis_order"] != "z,x,y"
        or not np.allclose(meta["spacing"], [1, 1, 1])
        or int(norm["n_brain"]) != meta["n_brain"]
        or int(norm["n_lesion"]) != meta["n_lesion"]
    ):
        raise ValueError(f"{case}: metadata mismatch")
    with np.load(archive, allow_pickle=False) as arrays:
        if set(arrays.files) != {"flair", "t1", "t2", "brain", "label"}:
            raise ValueError(f"{case}: missing or extra keys")
        brain = arrays["brain"]
        label = arrays["label"]
        if (
            brain.dtype != np.uint8
            or label.dtype != np.uint8
            or brain.max() > 1
            or label.max() > 3
            or brain.shape != (155, 240, 240)
            or label.shape != brain.shape
            or np.count_nonzero(brain) != meta["n_brain"]
            or np.count_nonzero(label) != meta["n_lesion"]
        ):
            raise ValueError(f"{case}: mask/label validation failed")
        outside = brain == 0
        for m in ("flair", "t1", "t2"):
            v = arrays[m]
            if (
                v.dtype != np.float16
                or v.shape != brain.shape
                or not meta[m]["lo"] < meta[m]["hi"]
                or any(float(norm[f"{m}_{k}"]) != meta[m][k] for k in ("lo", "hi"))
                or np.max(v.view(np.uint16)) > 0x3C00
                or np.any(v.view(np.uint16)[outside])
            ):
                raise ValueError(
                    f"{case}: invalid {m} intensity, type, geometry or brain mask"
                )
    return archive, description


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--proc", type=Path, default=Path("proc"))
    p.add_argument("--split", type=Path, default=Path("data/split.json"))
    p.add_argument("--norm", type=Path, default=Path("data/norm_params.csv"))
    p.add_argument("--out", type=Path, default=Path("proc_v1.tar"))
    p.add_argument("--checksums", type=Path, default=Path("data/checksums.txt"))
    args = p.parse_args()
    split = json.loads(args.split.read_text("utf-8"))
    ids = sorted(split["train"] + split["val"] + split["test"])
    if len(ids) != 484 or set(ids) != {f.stem for f in args.proc.glob("*.npz")}:
        raise ValueError("Expected exactly 484 proc archives from the v1.0 split")
    if set(ids) != {f.stem for f in (args.proc / "meta").glob("*.json")}:
        raise ValueError("Incomplete case metadata")
    with args.norm.open(encoding="utf-8", newline="") as file:
        records = list(csv.DictReader(file))
    norms = {r["case_id"]: r for r in records}
    if len(records) != len(ids) or set(norms) != set(ids):
        raise ValueError("Normalization CSV and subject split disagree")
    with TemporaryDirectory(dir=args.out.parent) as temp:
        stage = Path(temp) / "proc.tar"
        with tarfile.open(stage, "w") as tar:
            for i, case in enumerate(ids, 1):
                for file in validate(args.proc, case, norms[case]):
                    info = tarfile.TarInfo(
                        (Path("proc") / file.relative_to(args.proc)).as_posix()
                    )
                    info.size = file.stat().st_size
                    with file.open("rb") as handle:
                        tar.addfile(info, handle)
                if i % 50 == 0:
                    print(f"Validated and packed {i}/{len(ids)}", flush=True)
        with tarfile.open(stage, "r:") as tar:
            if len(tar.getmembers()) != 2 * len(ids):
                raise ValueError("Archive member count mismatch")
        with stage.open("rb") as file:
            digest = hashlib.file_digest(file, "sha256").hexdigest()
        stage.replace(args.out)
    lines = args.checksums.read_text("utf-8").splitlines()
    lines = [s for s in lines if s.split()[-1] != args.out.name]
    lines.append(f"{digest}  {args.out.name}")
    with TemporaryDirectory(dir=args.checksums.parent) as temp:
        staged = Path(temp) / "checksums.txt"
        staged.write_bytes(("\n".join(lines) + "\n").encode("utf-8"))
        staged.replace(args.checksums)
    print(f"{args.out}: {args.out.stat().st_size} bytes; SHA-256 {digest}", flush=True)


if __name__ == "__main__":
    main()
