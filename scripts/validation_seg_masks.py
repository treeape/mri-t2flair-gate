"""Export a verified validation-mask set or independently measure a delivered set."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import yaml

from src.data.dataset import read_case, split_cases
from src.eval.pilot import digest
from src.eval.validation_metrics import validate_dni
from src.eval.validation_seg import images_for_case, segmentation_metrics
from src.infer.seg_infer import load_weights, predict_mask


METHODS = ("S_w3", "S_w0.3", "G-b", "G-mc", "G-dis", "G-rand", "Global", "DNI")


def export_masks(args, cfg, cases, source):
    seg = args.delivery / "ckpt/SEG_flair_s42/best.pt"
    if digest(seg) != cfg["segmentation"]["checkpoint_sha256"]:
        raise ValueError("SEG weights differ from the G3 review configuration")
    pred = args.delivery / "preds"
    config = {**cfg, "fusion": {**cfg["fusion"]}}
    if args.dni_run is not None:
        config["fusion"]["DNI"] = {**cfg["fusion"]["DNI"], "run_id": args.dni_run}
    dni_run = None
    if "DNI" in args.methods:
        dni_run = validate_dni(pred, config, cases)
        if dni_run is None:
            raise ValueError(
                "Export the exact DNI validation prediction and pass its run ID first"
            )
    args.masks.mkdir(parents=True, exist_ok=False)
    for method in args.methods:
        (args.masks / method).mkdir()
    device = torch.device(args.device)
    model = load_weights(seg, device).to(memory_format=torch.channels_last)
    records = {m: {} for m in args.methods}
    for i, case in enumerate(cases, 1):
        data = read_case(args.proc, case, ("flair", "brain"))
        brain = data["brain"]
        first, last = np.flatnonzero(brain.any(axis=(1, 2)))[[0, -1]]
        extent = slice(max(first - 1, 0), min(last + 2, len(brain)))
        for method, image in images_for_case(
            data, pred, case, args.methods, config["fusion"], extent
        ):
            mask = np.zeros_like(brain)
            mask[extent] = predict_mask(
                model, image, brain[extent], device, args.batch_size
            )
            path = args.masks / method / f"{case}.npz"
            np.savez_compressed(path, mask=mask)
            records[method][case] = {
                "sha256": digest(path),
                "bytes": path.stat().st_size,
            }
        print(f"{i}/{len(cases)} segmented", flush=True)
    manifest = {
        **source,
        "seg_device": args.device,
        "inference_dtype": "float32",
        "methods": records,
    }
    if dni_run is not None:
        manifest.update(
            dni_run_id=dni_run,
            dni_manifest_sha256=digest(pred / dni_run / "verification.json"),
        )
    (args.masks / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )


def measure_masks(args, cfg, cases, source):
    manifest = json.loads((args.masks / "manifest.json").read_bytes())
    if any(manifest.get(key) != value for key, value in source.items()):
        raise ValueError(
            "Mask bundle provenance does not match the supplied validation inputs"
        )
    records = manifest["methods"]
    if set(records) != set(args.methods):
        raise ValueError("Unexpected method inventory")
    if "DNI" in records:
        run = manifest["dni_run_id"]
        config = {
            **cfg,
            "fusion": {**cfg["fusion"], "DNI": {**cfg["fusion"]["DNI"], "run_id": run}},
        }
        pred = args.delivery / "preds"
        validate_dni(pred, config, cases)
        if digest(pred / run / "verification.json") != manifest["dni_manifest_sha256"]:
            raise ValueError(
                "DNI mask source differs from the verified exact-point predictions"
            )
    for method, entries in records.items():
        subdir = args.masks / method
        if set(entries) != set(cases) or {f.stem for f in subdir.glob("*.npz")} != set(
            cases
        ):
            raise ValueError(f"Validation mask inventory differs for {method}")
    rows = []
    for case in cases:
        data = read_case(args.proc, case, ("brain", "label"))
        brain, truth = data["brain"], data["label"] > 0
        for method, entries in records.items():
            path = args.masks / method / f"{case}.npz"
            record = entries[case]
            if (
                path.stat().st_size != record["bytes"]
                or digest(path) != record["sha256"]
            ):
                raise ValueError(f"Mask checksum differs: {path}")
            with np.load(path, allow_pickle=False) as archive:
                if archive.files != ["mask"]:
                    raise ValueError(f"Unexpected mask keys: {path}")
                mask = archive["mask"]
            if (
                mask.shape != brain.shape
                or mask.dtype != np.uint8
                or mask.max() > 1
                or np.any(mask[brain == 0])
            ):
                raise ValueError(f"Mask format or brain region differs: {path}")
            rows.append((case, method, *segmentation_metrics(mask, truth)))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(("case_id", "method", "Dice", "HD95_mm"))
        writer.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("export", "measure"))
    p.add_argument("--delivery", type=Path, required=True)
    p.add_argument("--masks", type=Path, required=True)
    p.add_argument("--config", type=Path, default=Path("configs/eval_frozen.yaml"))
    p.add_argument("--proc", type=Path, default=Path("proc"))
    p.add_argument("--split", type=Path, default=Path("data/split.json"))
    p.add_argument("--dni-run")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    p.add_argument(
        "--out", type=Path, default=Path("results/val/b_eval/seg_received.csv")
    )
    args = p.parse_args()
    cases = split_cases(args.split, "val")
    cfg = yaml.safe_load(args.config.read_bytes())
    if len(cases) != 73 or digest(args.split) != cfg["split_sha256"]:
        raise ValueError("The mask set must cover the fixed 73-case validation split")
    source = {
        "contract_version": cfg["contract_version"],
        "split": "val",
        "case_ids": list(cases),
        "config_sha256": hashlib.sha256(
            json.dumps(cfg, sort_keys=True).encode("utf-8")
        ).hexdigest(),
        "split_sha256": digest(args.split),
        "prediction_manifest_sha256": digest(args.delivery / "verification.json"),
        "seg_ckpt_sha256": cfg["segmentation"]["checkpoint_sha256"],
    }
    if args.action == "export":
        export_masks(args, cfg, cases, source)
    else:
        measure_masks(args, cfg, cases, source)


if __name__ == "__main__":
    main()
