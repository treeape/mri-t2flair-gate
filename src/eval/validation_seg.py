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
from src.fusion.fuse import fuse
from src.infer.seg_infer import load_weights, predict_mask


DIRECT = {
    "C": ("C_t2_s42", "mu"),
    "S_w1": ("S_t2_w1_s42", "x"),
    "S_w3": ("S_t2_w3_s42", "x"),
    "S_w0.3": ("S_t2_w0.3_s42", "x"),
}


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


def load_prediction(pred, run, case, key):
    with np.load(pred / run / "val" / f"{case}.npz", allow_pickle=False) as archive:
        return archive[key]


def images_for_case(data, pred, case, methods, parameters, extent):
    brain = data["brain"][extent] > 0
    for method in methods:
        if method == "Real":
            image = data["flair"][extent]
        elif method in DIRECT:
            run, key = DIRECT[method]
            image = load_prediction(pred, run, case, key)[extent]
        elif method == "DNI":
            image = load_prediction(pred, parameters["DNI"]["run_id"], case, "x")[
                extent
            ]
        else:
            c_dir = pred / DIRECT["C"][0] / "val"
            with np.load(c_dir / f"{case}.npz", allow_pickle=False) as c:
                mu = c["mu"][extent][brain]
                sharp = load_prediction(pred, DIRECT["S_w1"][0], case, "x")[extent][
                    brain
                ]
                p = parameters[method]
                image = np.zeros(brain.shape, dtype=np.float32)
                image[brain] = fuse(
                    method,
                    mu,
                    sharp,
                    np.ones(mu.shape, dtype=bool),
                    tau=p.get("tau"),
                    alpha=p.get("alpha"),
                    b=c["b"][extent][brain] if method in {"G-b", "G-rand"} else None,
                    mc_var=c["mc_var"][extent][brain] if method == "G-mc" else None,
                    seed=p.get("seed", 0),
                )
        yield method, image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--delivery", type=Path, required=True)
    parser.add_argument("--proc", type=Path, default=Path("proc"))
    parser.add_argument("--split", type=Path, default=Path("data/split.json"))
    parser.add_argument("--config", type=Path)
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
    parameters = (
        yaml.safe_load(args.config.read_bytes())["fusion"] if args.config else {}
    )
    cases = split_cases(args.split, "val")[: args.limit]
    seg = args.delivery / "ckpt" / "SEG_flair_s42"
    meta = json.loads((seg / "run_meta.json").read_bytes())
    if digest(seg / "best.pt") != meta["ckpt_sha256"]:
        raise ValueError("SEG weight SHA-256 does not match run metadata")
    torch.set_num_threads(args.threads)
    device = torch.device("cpu")
    model = load_weights(seg / "best.pt", device).to(memory_format=torch.channels_last)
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
                data, args.delivery / "preds", case, pending, parameters, extent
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
