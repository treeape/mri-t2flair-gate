"""Create proc_v1 cases, metadata and the complete normalization table."""

import argparse
import csv
import gzip
import json
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import nibabel as nib
import numpy as np
from scipy import ndimage


MODES = ("flair", "t1", "t2")
SHAPE = (155, 240, 240)


def process_case(job):
    raw, out, case, channels = job
    name = case + ".nii.gz"
    # Stream the large 4D input into a memory-mapped NIfTI. Reading the whole
    # gzip member at once can exceed Windows' commit limit for parallel workers.
    with TemporaryDirectory(dir=out) as scratch:
        nifti = Path(scratch) / "image.nii"
        with gzip.open(raw / "imagesTr" / name, "rb") as src, nifti.open("wb") as dst:
            shutil.copyfileobj(src, dst, length=1024 * 1024)
        return convert(nifti, raw, out, case, channels)


def convert(nifti, raw, out, case, channels):
    name = case + ".nii.gz"
    image = nib.as_closest_canonical(nib.load(nifti))
    labels = nib.as_closest_canonical(nib.load(raw / "labelsTr" / name))
    if (
        image.shape != (240, 240, 155, 4)
        or labels.shape != image.shape[:3]
        or not np.allclose(image.affine, labels.affine)
        or nib.aff2axcodes(image.affine) != ("R", "A", "S")
        or not np.allclose(nib.affines.voxel_sizes(image.affine), 1)
    ):
        raise ValueError(f"{case}: incompatible image/label geometry")
    data = np.asanyarray(image.dataobj)
    volumes = {k: data[..., i].transpose(2, 0, 1) for k, i in channels.items()}
    lab = np.asanyarray(labels.dataobj).transpose(2, 0, 1)
    if not np.isin(lab, [0, 1, 2, 3]).all():
        raise ValueError(f"{case}: unexpected label")
    brain = np.zeros(SHAPE, dtype=bool)
    for v in volumes.values():
        if not np.isfinite(v).all():
            raise ValueError(f"{case}: nonfinite image")
        brain |= v > 0
    box = ndimage.find_objects(brain.view(np.uint8), max_label=1)[0]
    if box is None:
        raise ValueError(f"{case}: empty foreground")
    brain[box] = ndimage.binary_fill_holes(brain[box])
    mask = brain[box]
    meta = dict(
        case_id=case,
        preprocess_version="proc_v1",
        axis_order="z,x,y",
        affine_ras=image.affine.tolist(),
        spacing=nib.affines.voxel_sizes(image.affine).tolist(),
        n_brain=int(mask.sum()),
        n_lesion=int(np.count_nonzero(lab)),
        n_lesion_outside_brain=int(np.count_nonzero((lab > 0) & ~brain)),
    )
    arrays = {
        "brain": brain.astype(np.uint8),
        "label": np.ascontiguousarray(lab, dtype=np.uint8),
    }
    for key, volume in volumes.items():
        values = volume[box][mask].astype(np.float32)
        lo, hi = np.percentile(values, [0.5, 99.5])
        if not hi > lo:
            raise ValueError(f"{case}: invalid {key} percentiles")
        meta[key] = {"lo": float(lo), "hi": float(hi)}
        result = np.zeros(SHAPE, dtype=np.float16)
        result[box][mask] = np.clip((values - lo) / (hi - lo), 0, 1)
        arrays[key] = result
    if any(a.shape != SHAPE for a in arrays.values()):
        raise ValueError(f"{case}: invalid output shape")
    with TemporaryDirectory(dir=out) as scratch:
        archive = Path(scratch) / (case + ".npz")
        np.savez_compressed(archive, **arrays)
        description = Path(scratch) / (case + ".json")
        description.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        archive.replace(out / archive.name)
        description.replace(out / "meta" / description.name)
    return meta


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cases", default="all", help="all, pilot, or comma-separated IDs")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--split", type=Path, default=Path("data/split.json"))
    ap.add_argument("--norm_csv", type=Path, default=Path("data/norm_params.csv"))
    args = ap.parse_args()
    split = json.loads(args.split.read_text("utf-8"))
    ids = sorted(split["train"] + split["val"] + split["test"])
    selected = (
        ids
        if args.cases == "all"
        else (
            split["pilot_train"] + split["pilot_val"]
            if args.cases == "pilot"
            else args.cases.split(",")
        )
    )
    if (
        not selected
        or len(set(selected)) != len(selected)
        or set(selected) - set(ids)
        or args.workers < 1
    ):
        ap.error("Invalid case selection or worker count")
    modalities = json.loads((args.raw / "dataset.json").read_text("utf-8"))["modality"]
    indices = {value.lower(): int(key) for key, value in modalities.items()}
    channels = {k: indices[m] for k, m in zip(MODES, ("flair", "t1w", "t2w"))}
    (args.out / "meta").mkdir(parents=True, exist_ok=True)
    jobs = [(args.raw, args.out, case, channels) for case in selected]
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, meta in enumerate(pool.map(process_case, jobs), 1):
            row = {"case_id": meta["case_id"]}
            row.update({f"{m}_{p}": meta[m][p] for m in MODES for p in ("lo", "hi")})
            row.update(n_brain=meta["n_brain"], n_lesion=meta["n_lesion"])
            rows.append(row)
            if i % 20 == 0 or i == len(jobs):
                print(f"{i}/{len(jobs)}", flush=True)
    if args.cases == "all":
        args.norm_csv.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=args.norm_csv.parent) as scratch:
            temp = Path(scratch) / "norm.csv"
            with temp.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            temp.replace(args.norm_csv)


if __name__ == "__main__":
    main()
