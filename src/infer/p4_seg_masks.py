"""Export frozen P4 SEG masks and measure them against local proc_v1 labels."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import yaml

from src.data.dataset import read_case, split_cases
from src.infer.seg_images import DIRECT, images_for_case
from src.infer.seg_infer import load_weights, predict_mask


METHODS = ("Real", *DIRECT, "G-b", "G-mc", "G-dis", "G-rand", "Global", "DNI")


def digest_bytes(data):
    return hashlib.sha256(data).hexdigest()


def settings(args):
    raw_config = args.config.read_bytes().replace(b"\r\n", b"\n")
    cfg = yaml.safe_load(raw_config)
    cases = split_cases(args.split, "test")
    raw_manifest = (args.delivery / "verification.json").read_bytes()
    manifest = json.loads(raw_manifest)
    source = json.loads((args.delivery / "intake.json").read_bytes())
    if (
        cfg["g3_status"] != "frozen"
        or not cfg["frozen_on"]
        or len(cases) != 73
        or manifest["split"] != "test"
        or manifest["cases"] != list(cases)
        or source["eval_config_sha256"] != digest_bytes(raw_config)
        or source["manifest_sha256"] != digest_bytes(raw_manifest)
        or cfg["split_sha256"] != digest_bytes(args.split.read_bytes())
        or cfg["test_ids_sha256"] != digest_bytes(",".join(sorted(cases)).encode())
    ):
        raise ValueError(
            "Mask export requires the same staged test inputs and frozen config"
        )
    provenance = {
        "g3_freeze_commit": source["g3_freeze_commit"],
        "config_sha256": source["eval_config_sha256"],
        "prediction_manifest_sha256": source["manifest_sha256"],
        "test_ids_sha256": cfg["test_ids_sha256"],
        "seg_ckpt_sha256": cfg["segmentation"]["checkpoint_sha256"],
        "methods": list(METHODS),
    }
    return cfg, cases, provenance


def export(args, cfg, cases, provenance):
    if (
        args.ckpt is None
        or digest_bytes(args.ckpt.read_bytes()) != provenance["seg_ckpt_sha256"]
    ):
        raise ValueError("SEG checkpoint differs from the frozen checksum")
    device = torch.device(args.device)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = load_weights(args.ckpt, device).to(memory_format=torch.channels_last)
    run = {
        **provenance,
        "device": args.device,
        "torch": str(torch.__version__),
        "precision": "float32",
        "cuda_tf32": False,
        "batch_size": args.batch_size,
    }
    if device.type == "cuda":
        run["hardware"] = torch.cuda.get_device_name(device)
    args.masks.mkdir(parents=True, exist_ok=args.resume)
    run_path = args.masks / "run.json"
    if run_path.exists() and json.loads(run_path.read_bytes()) != run:
        raise ValueError(
            "Choose a separate mask directory for changed inference settings"
        )
    run_path.write_text(json.dumps(run, indent=2) + "\n", encoding="utf-8")
    for index, case in enumerate(cases, 1):
        target = args.masks / f"{case}.npz"
        if args.resume and target.is_file():
            continue
        data = read_case(args.proc, case, ("flair", "brain"))
        brain = data["brain"]
        first, last = np.flatnonzero(brain.any(axis=(1, 2)))[[0, -1]]
        extent = slice(max(first - 1, 0), min(last + 2, len(brain)))
        masks = {}
        for method, image in images_for_case(
            data, args.delivery / "preds", case, METHODS, cfg["fusion"], extent, "test"
        ):
            mask = np.zeros_like(brain)
            mask[extent] = predict_mask(
                model, image, brain[extent], device, args.batch_size
            )
            masks[method] = mask
        draft = target.with_suffix(".tmp")
        with draft.open("wb") as stream:
            np.savez_compressed(stream, **masks)
        draft.replace(target)
        print(f"{index}/{len(cases)} {case}: {len(masks)} SEG masks", flush=True)


def measure(args, cases, provenance):
    import csv

    from src.eval.validation_seg import segmentation_metrics

    run = json.loads((args.masks / "run.json").read_bytes())
    if any(run.get(k) != v for k, v in provenance.items()):
        raise ValueError("SEG mask provenance differs from the frozen test inputs")
    if {path.stem for path in args.masks.glob("*.npz")} != set(cases):
        raise ValueError("SEG masks must cover the fixed 73 case IDs")
    args.out.parent.mkdir(exist_ok=True, parents=True)
    temp = args.out.with_suffix(".tmp")
    with temp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("case_id", "method", "Dice", "HD95_mm"))
        for index, case in enumerate(cases, 1):
            data = read_case(args.proc, case, ("brain", "label"))
            brain, truth = data["brain"] > 0, data["label"] > 0
            with np.load(args.masks / f"{case}.npz", allow_pickle=False) as all_masks:
                if set(all_masks.files) != set(METHODS):
                    raise ValueError(f"{case}: incomplete SEG mask set")
                for method in METHODS:
                    mask = all_masks[method]
                    if (
                        mask.shape != truth.shape
                        or mask.dtype != np.uint8
                        or mask.max() > 1
                        or mask[~brain].any()
                    ):
                        raise ValueError(f"{case} {method}: invalid SEG mask")
                    writer.writerow((case, method, *segmentation_metrics(mask, truth)))
            if index % 10 == 0 or index == len(cases):
                print(
                    f"{index}/{len(cases)} test cases scored for Dice and HD95",
                    flush=True,
                )
    temp.replace(args.out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("export", "measure"))
    parser.add_argument("--delivery", type=Path, required=True)
    parser.add_argument("--masks", type=Path, required=True)
    parser.add_argument("--ckpt", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--config", type=Path, default=Path("configs/eval_frozen.yaml"))
    parser.add_argument("--split", type=Path, default=Path("data/split.json"))
    parser.add_argument("--proc", type=Path, default=Path("proc"))
    parser.add_argument(
        "--out", type=Path, default=Path("results/test/segmentation_per_case.csv")
    )
    args = parser.parse_args()
    cfg, cases, provenance = settings(args)
    if args.action == "export":
        export(args, cfg, cases, provenance)
    else:
        measure(args, cases, provenance)


if __name__ == "__main__":
    main()
