"""Evaluate A's frozen segmenter on P3 validation images on CPU."""

import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy import ndimage as ndi
import torch
import yaml

from src.data.dataset import read_case, split_cases
from src.eval.pilot import digest
from src.eval.run_eval import crop
from src.infer.seg_images import DIRECT, images_for_case
from src.infer.seg_infer import load_weights, predict_mask


def segmentation_metrics(mask, truth):
    mask, truth = np.asarray(mask, dtype=bool), np.asarray(truth, dtype=bool)
    n, m = np.count_nonzero(mask), np.count_nonzero(truth)
    if not n or not m:
        return (0.0, np.inf) if n or m else (1.0, 0.0)
    dice = 2 * np.count_nonzero(mask & truth) / (n + m)
    box = crop(mask | truth, pad=1)
    a, b = mask[box], truth[box]
    a = a & ~ndi.binary_erosion(a)
    b = b & ~ndi.binary_erosion(b)
    d_ab = ndi.distance_transform_edt(~b)[a]
    d_ba = ndi.distance_transform_edt(~a)[b]
    return dice, float(max(np.percentile(d_ab, 95), np.percentile(d_ba, 95)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--delivery", type=Path, required=True)
    parser.add_argument("--proc", type=Path, default=Path("proc"))
    parser.add_argument("--split", type=Path, default=Path("data/split.json"))
    parser.add_argument("--config", type=Path)
    parser.add_argument("--cohort", choices=("val", "test"), default="val")
    parser.add_argument("--ckpt", type=Path, help="Verified SEG checkpoint for P4 test inference")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--methods",
        nargs="+",
        default=["Real"],
        choices=["Real", *DIRECT, "G-b", "G-mc", "G-dis", "G-rand", "Global", "DNI"],
    )
    parser.add_argument("--limit", type=int)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Continue with the same inputs and settings, skipping complete rows",
    )
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    if args.cohort == "test":
        from src.eval.p4_delivery import frozen_settings, staged_manifest

        if args.config is None or args.ckpt is None:
            parser.error("Test segmentation requires the frozen config and SEG checkpoint")
        cfg, cases, runs, config_hash = frozen_settings(args.config, args.split)
        staged_manifest(args.delivery, cfg, cases, runs, config_hash)
        parameters = cfg["fusion"]
        weight, checksum = args.ckpt, cfg["segmentation"]["checkpoint_sha256"]
    else:
        parameters = yaml.safe_load(args.config.read_bytes())["fusion"] if args.config else {}
        cases = split_cases(args.split, "val")
        seg = args.delivery / "ckpt" / "SEG_flair_s42"
        meta = json.loads((seg / "run_meta.json").read_bytes())
        weight, checksum = seg / "best.pt", meta["ckpt_sha256"]
    cases = cases[: args.limit]
    if digest(weight) != checksum:
        raise ValueError("SEG weight SHA-256 does not match run metadata")
    torch.set_num_threads(args.threads)
    device = torch.device("cpu")
    model = load_weights(weight, device).to(memory_format=torch.channels_last)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    append = args.resume and args.out.exists()
    if append:
        with args.out.open(encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                pair = (row["case_id"], row["method"])
                if pair in done or pair[0] not in cases or pair[1] not in args.methods:
                    raise ValueError(
                        f"Unexpected row in existing segmentation table: {pair}"
                    )
                float(row["Dice"])
                float(row["HD95_mm"])
                done.add(pair)
    with args.out.open("a" if append else "w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        if not append:
            writer.writerow(("case_id", "method", "Dice", "HD95_mm"))
        stream.flush()
        for case in cases:
            pending = [method for method in args.methods if (case, method) not in done]
            if not pending:
                continue
            start = perf_counter()
            data = read_case(args.proc, case, ("flair", "brain", "label"))
            brain = data["brain"]
            truth = data["label"] > 0
            # Remove empty axial tails while retaining the neighboring context.
            first, last = np.flatnonzero(brain.any(axis=(1, 2)))[[0, -1]]
            extent = slice(max(first - 1, 0), min(last + 2, len(brain)))
            for method, image in images_for_case(
                data, args.delivery / "preds", case, pending, parameters, extent, args.cohort
            ):
                mask = np.zeros_like(brain)
                mask[extent] = predict_mask(
                    model, image, brain[extent], device, args.batch_size
                )
                writer.writerow((case, method, *segmentation_metrics(mask, truth)))
                stream.flush()
            print(
                f"{case}: {len(pending)} methods in {perf_counter() - start:.1f}s",
                flush=True,
            )


if __name__ == "__main__":
    main()
