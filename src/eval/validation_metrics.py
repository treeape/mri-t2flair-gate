"""Apply the proposed G3 parameters to validation predictions and review thresholds."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
import yaml

from src.data.dataset import split_cases
from src.eval.hallucination import CONNECTED, regions, fh_components
from src.eval.metrics import evaluate
from src.eval.pilot import (
    digest,
    edge_stencil,
    gradient_on_edge,
    load_case,
    uncertainty,
)
from src.eval.pilot_report import plot_slices
from src.eval.run_eval import crop
from src.eval.validation import RUNS, CONTROLS
from src.fusion.fuse import fuse


def fh_candidates(real, prediction, outside, threshold, delta):
    return (
        outside
        & (real <= threshold)
        & (prediction > threshold)
        & (prediction - real >= delta)
    )


def fh_volume(flags, minimum):
    if not flags.any():
        return 0
    return fh_components(flags[crop(flags, pad=0)], minimum)[0]


def audit(case, data, x, sharp, masks, cfg, output, z_offset):
    t2, brain, lesion = data["t2"], data["brain"] > 0, data["label"] > 0
    candidate = fh_candidates(x, sharp, masks["out"], cfg["t_h"], cfg["delta"])
    vol, count, fh = fh_components(candidate, cfg["v_min"])
    labels, n = ndi.label(fh, structure=CONNECTED)
    sizes = np.bincount(labels.ravel(), minlength=n + 1)[1:]
    proxy = (
        brain & (t2 > np.percentile(t2[brain], 90)) & (x < np.percentile(x[brain], 20))
    )
    near_fraction = (
        float(np.mean(ndi.distance_transform_edt(~proxy)[fh] <= 5))
        if vol and proxy.any()
        else np.nan
    )
    z = int(np.argmax(fh.sum(axis=(1, 2)) if vol else lesion.sum(axis=(1, 2))))
    panels = [
        ("T2w", t2[z]),
        ("Real FLAIR", x[z]),
        ("S_w1", sharp[z]),
        ("Real FLAIR + FH", x[z]),
    ]
    plot_slices(
        panels,
        output / f"{case}.png",
        f"{case} | axial z={z+z_offset} | FH {vol} mm³",
        fh=fh[z],
    )
    return dict(
        case_id=case,
        z=z + z_offset,
        FH_vol=vol,
        FH_count=count,
        largest=int(max(sizes, default=0)),
        kept_10_to_19=int(np.count_nonzero((sizes >= 10) & (sizes < 20))),
        CSF_neighbor_fraction=near_fraction,
    )


def predictions(pred, runs, case, box, volumes, brain, cfg):
    for method, run in runs.items():
        if method in volumes:
            yield method, volumes[method]
        else:
            with np.load(pred / run / "val" / f"{case}.npz", allow_pickle=False) as a:
                image = np.ascontiguousarray(a["x"][box], dtype=np.float32)
            yield method, image
    for method in (*CONTROLS, "G-rand"):
        p = cfg["fusion"][method]
        yield method, fuse(
            method,
            volumes["C"],
            volumes["S_w1"],
            brain,
            tau=p.get("tau"),
            alpha=p.get("alpha"),
            b=volumes["b"],
            mc_var=volumes["mc_var"],
            seed=p.get("seed", 0),
        )


def evaluation(job):
    case, proc, pred, cfg, prep, output, exact_dni, cache, core_only = job
    path = cache / f"{case}.json"
    if path.exists() and (
        case not in prep["val_monitor"] or (output / f"{case}.png").exists()
    ):
        return json.loads(path.read_bytes())
    runs = dict(RUNS)
    if exact_dni:
        runs["DNI"] = exact_dni
    required = {k: runs[k] for k in ("C", "S_w1")}
    data, volumes, box = load_case(proc, pred, case, runs=required, split="val")
    x, brain, label = data["flair"].astype(np.float32), data["brain"] > 0, data["label"]
    masks = regions(brain, label > 0)
    threshold, delta, v_min = cfg["t_h"], cfg["delta"], cfg["v_min"]
    row = {}
    if case in prep["val_monitor"]:
        row = audit(case, data, x, volumes["S_w1"], masks, cfg, output, box[0].start)
    results, uu, ss = [], [], []
    if core_only:
        stencil = edge_stencil(masks["edge"])
        reference = gradient_on_edge(x, stencil)
    for method, volume in predictions(pred, runs, case, box, volumes, brain, cfg):
        if core_only:
            flags = fh_candidates(x, volume, masks["out"], threshold, delta)
            metrics = dict(
                MAE=float(np.mean(np.abs(x[brain] - volume[brain]), dtype=np.float64)),
                Sh_edge=float(gradient_on_edge(volume, stencil) / reference),
                FH_vol=fh_volume(flags, v_min),
            )
        else:
            metrics, fh = evaluate(
                x, volume, brain, label, threshold=threshold, delta=delta, v_min=v_min
            )
        results.append(dict(case_id=case, method=method, **metrics))
        if method == "S_w1" and not core_only:
            uu = [
                dict(case_id=case, **r)
                for r in uncertainty(
                    x, volume, volumes["C"], volumes["b"], volumes["mc_var"], brain, fh
                )
            ]
        if method in {"C", "S_w1", "G-b", "Global"}:
            for setting in prep["sensitivity_settings"]:
                t = threshold * (setting["t_h"] / prep["t_h"])
                d = delta * (setting["delta"] / prep["delta"])
                flags = fh_candidates(x, volume, masks["out"], t, d)
                n = fh_volume(flags, v_min)
                ss.append(
                    dict(
                        case_id=case,
                        method=method,
                        setting=setting["id"],
                        t_h=t,
                        delta=d,
                        FH_vol=n,
                    )
                )
    result = results, uu, ss, row
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(result), encoding="utf-8")
    temp.replace(path)
    return result


def summarize(out, metrics, unc, sens, review):
    tables = {
        "metrics_per_case": pd.DataFrame(metrics),
        "sensitivity_per_case": pd.DataFrame(sens),
        "threshold_review_cases": pd.DataFrame(review),
    }
    if unc:
        tables["uncertainty_per_case"] = pd.DataFrame(unc)
    for name, frame in tables.items():
        frame.to_csv(out / f"{name}.csv", index=False)
    tables["metrics_per_case"].drop(columns="case_id").groupby("method").mean().to_csv(
        out / "metrics_means.csv"
    )
    if unc:
        (
            tables["uncertainty_per_case"]
            .groupby(["target", "signal"])[["AUROC", "AUPRC", "AUSE"]]
            .mean()
            .to_csv(out / "uncertainty_means.csv")
        )
    sensitivity = tables["sensitivity_per_case"]
    wide = sensitivity.pivot(
        index=["setting", "case_id"], columns="method", values="FH_vol"
    )
    wide["S_w1_minus_C"] = wide["S_w1"] - wide["C"]
    wide["G-b_minus_Global"] = wide["G-b"] - wide["Global"]
    wide.groupby(level="setting").mean().to_csv(out / "sensitivity_means.csv")


def draw_scan(out, curves_path):
    curves = pd.read_csv(curves_path)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained", sharey=True)
    for method, group in curves.groupby("method", sort=False):
        axis = axes[1] if method in {"Global", "DNI"} else axes[0]
        axis.plot(group.parameter, group.R, ".-", lw=1.2, label=method)
    axes[0].set(xscale="log", xlabel="Gate scale τ", ylabel="Sharpness retention R")
    axes[1].set(xlabel="Interpolation α")
    for axis in axes:
        axis.axhline(0.70, ls="--", lw=0.8, color="#606060")
        axis.legend(frameon=False)
        axis.grid(alpha=0.2)
    fig.savefig(out / "sharpness_selection.png", dpi=160)
    plt.close(fig)


def validate_dni(pred, config, cases):
    point = config["fusion"]["DNI"]
    run = point.get("run_id")
    if run is None:
        return None
    if Path(run).name != run:
        raise ValueError("DNI run ID must name one directory")
    directory = pred / run
    meta = json.loads((directory / "run_meta.json").read_bytes())
    hashes = config["checkpoint_sha256"]
    if (
        meta["run_id"] != run
        or meta["contract_version"] != config["contract_version"]
        or meta["splits_exported"] != ["val"]
        or not np.isclose(meta["alpha"], point["alpha"], rtol=0, atol=1e-9)
        or meta["endpoints"]
        != {"c_sha256": hashes["C_t2_s42"], "s_w1_sha256": hashes["S_t2_w1_s42"]}
        or {path.stem for path in (directory / "val").glob("*.npz")} != set(cases)
    ):
        raise ValueError("DNI export does not match the selected weight interpolation")
    verify = json.loads((directory / "verification.json").read_bytes())
    if set(verify) != set(cases):
        raise ValueError("DNI's SHA-256 manifest must cover all validation cases")
    for case, record in verify.items():
        path = directory / "val" / f"{case}.npz"
        if path.stat().st_size != record["bytes"] or digest(path) != record["sha256"]:
            raise ValueError(f"DNI file checksum differs: {case}")
    return run


def evaluate_dni_point(args, cfg, cases):
    cfg["fusion"]["DNI"]["run_id"] = args.dni_run
    pred = args.delivery / "preds"
    run = validate_dni(pred, cfg, cases)
    run_directory = pred / run
    manifest = {
        "runs": {
            run: {
                "cases": json.loads((run_directory / "verification.json").read_bytes())
            }
        }
    }
    rows = []
    for case in cases:
        data, volumes, _ = load_case(
            args.proc, pred, case, manifest, runs={"DNI": run}, split="val"
        )
        metrics, _ = evaluate(
            data["flair"],
            volumes["DNI"],
            data["brain"],
            data["label"],
            threshold=cfg["t_h"],
            delta=cfg["delta"],
            v_min=cfg["v_min"],
        )
        rows.append({"case_id": case, "method": "DNI", **metrics})
    table = pd.DataFrame(rows)
    reference = json.loads((args.out / "selection.json").read_bytes())
    means = table.mean(numeric_only=True).to_dict()
    actual_r = (means["Sh_edge"] - reference["C"]) / (
        reference["S_w1"] - reference["C"]
    )
    run_meta = json.loads((run_directory / "run_meta.json").read_bytes())
    report = {
        "case_count": len(cases),
        "run_id": run,
        "alpha": run_meta["alpha"],
        "device": run_meta["gpu"],
        "checkpoint_sha256": run_meta["ckpt_sha256"],
        "endpoint_sha256": run_meta["endpoints"],
        "target_R": cfg["R_target"],
        "measured_R": actual_r,
        "metric_means": means,
    }
    table.to_csv(args.out / "dni_metrics_per_case.csv", index=False)
    (args.out / "dni_working_point.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"{len(cases)} DNI cases | alpha={run_meta['alpha']:.10f} | measured R={actual_r:.6f}",
        flush=True,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--delivery", type=Path, required=True)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--proc", type=Path, default=Path("proc"))
    p.add_argument("--split", type=Path, default=Path("data/split.json"))
    p.add_argument("--prep", type=Path, default=Path("results/val/preparation.json"))
    p.add_argument("--out", type=Path, default=Path("results/val/b_eval"))
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--cache", type=Path, default=Path("tmp/p3_metric_cache"))
    p.add_argument(
        "--dni-run", help="Evaluate only this verified DNI working-point export"
    )
    p.add_argument(
        "--core-only",
        action="store_true",
        help="Compute matching and FH checks before additional metrics",
    )
    args = p.parse_args()
    cfg = yaml.safe_load(args.config.read_bytes())
    prep = json.loads(args.prep.read_bytes())
    cases = split_cases(args.split, "val")
    if len(cases) != 73 or tuple(prep["val_monitor"]) != cases[:20]:
        raise ValueError("Must run on the fixed validation cohort")
    if args.dni_run:
        if digest(args.split) != cfg["split_sha256"]:
            raise ValueError(
                "Validation cohort checksum differs from the review configuration"
            )
        evaluate_dni_point(args, cfg, cases)
        return
    output = args.out / "threshold_review"
    output.mkdir(parents=True, exist_ok=True)
    exact_dni = validate_dni(args.delivery / "preds", cfg, cases)
    signature = hashlib.sha256(
        json.dumps(
            [
                cfg,
                prep,
                str(args.proc.resolve()),
                str(args.delivery.resolve()),
                digest(args.delivery / "verification.json"),
                args.core_only,
            ],
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()
    cache = args.cache / signature
    cache.mkdir(parents=True, exist_ok=True)
    inputs = [
        (
            case,
            args.proc,
            args.delivery / "preds",
            cfg,
            prep,
            output,
            exact_dni,
            cache,
            args.core_only,
        )
        for case in cases
    ]
    metrics, unc, sens, review = [], [], [], []

    def collect(results):
        for i, (a, b, c, d) in enumerate(results, 1):
            metrics.extend(a)
            unc.extend(b)
            sens.extend(c)
            if d:
                review.append(d)
            if i % 5 == 0 or i == len(cases):
                print(f"{i}/{len(cases)} validation cases evaluated", flush=True)

    if args.workers == 1:
        collect(map(evaluation, inputs))
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            collect(pool.map(evaluation, inputs))
    summarize(args.out, metrics, unc, sens, review)
    curves = args.out / "scan_means.csv"
    if curves.exists():
        draw_scan(args.out, curves)


if __name__ == "__main__":
    main()
