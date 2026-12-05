"""Verify the P3 delivery and evaluate matched methods on the fixed validation split."""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from src.data.dataset import split_cases
from src.eval.hallucination import regions
from src.eval.pilot import (
    GRIDS,
    TARGET,
    digest,
    edge_stencil,
    gradient_on_edge,
    load_case,
)
from src.eval.pilot_report import crossing

RUNS = {
    "C": "C_t2_s42",
    "S_w1": "S_t2_w1_s42",
    "S_w3": "S_t2_w3_s42",
    "S_w0.3": "S_t2_w0.3_s42",
    **{f"DNI-{a:.1f}": f"DNI_t2_w1_a{a:.1f}" for a in (0.2, 0.4, 0.6, 0.8)},
}
CONTROLS = ("G-b", "G-mc", "G-dis", "Global")


def verify_delivery(delivery, split, cases):
    manifest = json.loads((delivery / "verification.json").read_bytes())
    if (
        manifest["case_ids"] != list(cases)
        or manifest["split_sha256"] != digest(split)
        or manifest["prediction_count"] != len(RUNS) * len(cases)
        or set(manifest["runs"]) != set(RUNS.values())
    ):
        raise ValueError("Delivery does not match the 73-case P3 cohort")
    for run in RUNS.values():
        directory = delivery / "preds" / run
        meta = json.loads((directory / "run_meta.json").read_bytes())
        record = manifest["runs"][run]
        if (
            meta != record["metadata"]
            or meta["splits_exported"] != ["val"]
            or meta["contract_version"] != "v1.0"
            or meta["run_id"] != run
            or meta["seed"] != 42
            or meta["training_git_commit"] != manifest["training_git_commit"]
            or set(record["cases"]) != set(cases)
            or {p.stem for p in (directory / "val").glob("*.npz")} != set(cases)
        ):
            raise ValueError(f"Invalid run metadata or inventory: {run}")
    seg = delivery / "ckpt/SEG_flair_s42"
    dice = json.loads((seg / "val_dice.json").read_bytes())
    seg_meta = json.loads((seg / "run_meta.json").read_bytes())
    seg_hash = digest(seg / "best.pt")
    if (
        seg_hash != dice["ckpt_sha256"]
        or seg_hash != seg_meta["ckpt_sha256"]
        or seg_hash != manifest["segmentation"]["ckpt_sha256"]
        or dice["case_dice"] != manifest["segmentation"]["case_dice"]
        or set(dice["case_dice"]) != set(cases)
        or not np.isclose(np.mean(list(dice["case_dice"].values())), dice["mean_dice"])
    ):
        raise ValueError("SEG checkpoint or reported Dice inventory differs")
    epochs = {}
    for run, expected in {
        "C_t2_s42": 15,
        "S_t2_w1_s42": 8,
        "S_t2_w3_s42": 8,
        "S_t2_w0.3_s42": 8,
        "SEG_flair_s42": 20,
    }.items():
        with (delivery / "ckpt" / run / "epochs.csv").open(
            encoding="utf-8", newline=""
        ) as f:
            sequence = [int(row["epoch"]) for row in csv.DictReader(f)]
        if sequence != list(range(1, expected + 1)):
            raise ValueError(f"Incorrect epoch sequence: {run}")
        epochs[run] = expected
    return manifest, dice, epochs


def edge_scores(x, edge, volumes):
    stencil = edge_stencil(edge)
    points = [point for pair in zip(stencil[::3], stencil[1::3]) for point in pair]
    mu = np.stack([volumes["C"][p] for p in points])
    difference = np.stack([volumes["S_w1"][p] for p in points]) - mu
    return {
        "mu": mu,
        "difference": difference,
        "G-b": np.stack([volumes["b"][p] for p in points]),
        "G-mc": np.sqrt(np.stack([volumes["mc_var"][p] for p in points])),
        "G-dis": np.abs(difference),
        "steps": np.stack(stencil[2::3]),
        "reference": gradient_on_edge(x, stencil),
    }


def sharpness_at(method, param, features):
    gate = param if method == "Global" else np.exp(-features[method] / param)
    values = features["mu"] + gate * features["difference"]
    derivatives = (values[1::2] - values[::2]) / features["steps"]
    return float(
        np.sqrt((derivatives * derivatives).sum(axis=0)).mean() / features["reference"]
    )


def scan_case(job):
    case, proc, pred, manifest, cache = job
    data, volumes, _ = load_case(proc, pred, case, manifest, runs=RUNS, split="val")
    x = data["flair"].astype(np.float32)
    brain = data["brain"] > 0
    edge = regions(brain, data["label"] > 0)["edge"]
    stencil = edge_stencil(edge)
    reference = gradient_on_edge(x, stencil)
    features = edge_scores(x, edge, volumes)
    np.savez(cache / f"{case}.npz", **features)
    rows, fidelity = [], []
    for method, run in RUNS.items():
        mae = np.mean(np.abs(volumes[method][brain] - x[brain]), dtype=np.float64)
        if abs(mae - manifest["runs"][run]["cases"][case]["brain_mae"]) > 1e-6:
            raise ValueError(f"{case}: brain MAE disagrees with A's {method} value")
        fidelity.append(
            dict(
                case_id=case,
                method=method,
                MAE=mae,
                Sh_edge=gradient_on_edge(volumes[method], stencil) / reference,
            )
        )
    for method in CONTROLS:
        rows.extend(
            dict(
                case_id=case,
                method=method,
                parameter=float(p),
                Sh_edge=sharpness_at(method, p, features),
            )
            for p in GRIDS[method]
        )
    return rows, fidelity


def execute_scan(args, cases, manifest, dice, epochs, cache):
    jobs = (
        (case, args.proc, args.delivery / "preds", manifest, cache) for case in cases
    )
    grid, direct = [], []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, (g, d) in enumerate(pool.map(scan_case, jobs), 1):
            grid.extend(g)
            direct.extend(d)
            if i % 10 == 0 or i == len(cases):
                print(f"{i}/{len(cases)} cases verified and scanned", flush=True)
    direct = pd.DataFrame(direct)
    direct.to_csv(args.out / "direct_check.csv", index=False)
    means = direct.groupby("method").Sh_edge.mean()
    c, s = float(means["C"]), float(means["S_w1"])
    if abs(s - c) < 1e-9:
        raise ValueError("C and S_w1 sharpness are equal, so R is undefined")
    for method, alpha in zip(
        ("C", "DNI-0.2", "DNI-0.4", "DNI-0.6", "DNI-0.8", "S_w1"), np.linspace(0, 1, 6)
    ):
        grid.extend(
            dict(
                case_id=row.case_id, method="DNI", parameter=alpha, Sh_edge=row.Sh_edge
            )
            for row in direct.loc[direct.method == method].itertuples()
        )
    frame = pd.DataFrame(grid)
    frame.to_csv(args.out / "scan_per_case.csv", index=False)
    curves = frame.groupby(["method", "parameter"], as_index=False).Sh_edge.mean()
    curves["R"] = (curves.Sh_edge - c) / (s - c)
    curves.to_csv(args.out / "scan_means.csv", index=False)
    points = {}
    for method, table in curves.groupby("method"):
        parameter, count = crossing(table)
        if not np.isfinite(parameter):
            raise ValueError(f"{method}: scanned curve does not bracket R={TARGET}")
        points[method] = dict(
            grid_parameter=float(parameter),
            crossings=count,
            R_min=float(table.R.min()),
            R_max=float(table.R.max()),
        )
    # Reuse edge neighborhoods to refine the image-space blend within the same grid bracket.
    target = c + TARGET * (s - c)
    for method in CONTROLS:
        table = curves.loc[curves.method == method, "parameter"].to_numpy()
        point = points[method]
        p = point["grid_parameter"]
        idx = min(max(np.searchsorted(table, p), 1), len(table) - 1)
        samples = []
        for case in cases:
            with np.load(cache / f"{case}.npz", allow_pickle=False) as a:
                samples.append(
                    {
                        k: a[k]
                        for k in ("mu", "difference", "steps", "reference", method)
                        if k in a.files
                    }
                )

        def objective(parameter):
            return (
                np.mean([sharpness_at(method, parameter, sample) for sample in samples])
                - target
            )

        lo, hi = table[idx - 1 : idx + 1]
        chosen = brentq(objective, lo, hi, xtol=1e-8)
        point["parameter"] = float(chosen)
        point["measured_R"] = float(TARGET + objective(chosen) / (s - c))
    result = dict(
        case_count=len(cases),
        C=c,
        S_w1=s,
        R_target=TARGET,
        points=points,
        checkpoint_hashes={
            run: rec["metadata"]["ckpt_sha256"] for run, rec in manifest["runs"].items()
        },
        seg_ckpt_sha256=dice["ckpt_sha256"],
        A_reported_real_Dice=dice["mean_dice"],
        prediction_files=manifest["prediction_count"],
        arrays=len(cases) * 10,
        epochs=epochs,
    )
    (args.out / "selection.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(result), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--delivery", type=Path, required=True)
    p.add_argument("--proc", type=Path, default=Path("proc"))
    p.add_argument("--split", type=Path, default=Path("data/split.json"))
    p.add_argument("--out", type=Path, default=Path("results/val/b_eval"))
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    cases = split_cases(args.split, "val")
    if len(cases) != 73:
        raise ValueError("Expected 73 validation cases")
    args.out.mkdir(parents=True, exist_ok=True)
    manifest, dice, epochs = verify_delivery(args.delivery, args.split, cases)
    with TemporaryDirectory(prefix="p3_scan_") as scratch:
        execute_scan(args, cases, manifest, dice, epochs, Path(scratch))


if __name__ == "__main__":
    main()
