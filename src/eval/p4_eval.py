"""Score the frozen P4 test predictions once, or independently replay selected cases."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import chain
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from src.data.dataset import read_case
from src.eval.metrics import MetricReference
from src.eval.p4_delivery import frozen_settings, sha256, staged_manifest
from src.eval.pilot import read_prediction, uncertainty
from src.eval.run_eval import crop
from src.eval.validation_metrics import predictions


def failure_proxies(real, pred, data, b, brain, fh):
    t2 = data["t2"].astype(np.float32)
    low_b = np.percentile(b[brain], 20)
    confident_error = brain & (b <= low_b) & (np.abs(pred - real) > 0.20)
    proxy = (
        brain
        & (t2 > np.percentile(t2[brain], 90))
        & (real < np.percentile(real[brain], 20))
    )
    near_fh = (
        int(np.count_nonzero(ndi.distance_transform_edt(~proxy)[fh] <= 5))
        if proxy.any() and fh.any()
        else 0
    )
    return {
        "F3_low_b_cutoff": float(low_b),
        "F3_confident_error_mm3": int(confident_error.sum()),
        "F4_FH_near_CSF_proxy_mm3": near_fh,
    }


def frozen_case(job):
    case, proc, pred, runs, cfg, records, progress = job
    target = progress / f"{case}.json" if progress else None
    if target and target.is_file():
        return json.loads(target.read_bytes())
    original = read_case(proc, case, ("flair", "brain", "label", "t2"))
    full_brain = original["brain"] > 0
    box = crop(full_brain | (original["label"] > 0))
    data = {k: np.ascontiguousarray(v[box]) for k, v in original.items()}
    del original

    def checked(method, run):
        return read_prediction(
            pred / run / "test" / f"{case}.npz",
            method,
            full_brain,
            box,
            records[run][case],
        )

    core_runs = {method: runs[method] for method in ("C", "S_w1")}
    volumes = {
        k: v
        for method, run in core_runs.items()
        for k, v in checked(method, run).items()
    }
    fused_and_endpoints = predictions(
        pred, core_runs, case, box, volumes, data["brain"] > 0, cfg
    )
    remaining = (
        (method, checked(method, run)[method])
        for method, run in runs.items()
        if method not in core_runs
    )
    real = data["flair"].astype(np.float32)
    brain, label = data["brain"] > 0, data["label"]
    volume = int(np.count_nonzero(label))
    strata = ("small", "middle", "large")
    stratum = strata[
        np.searchsorted(cfg["lesion_volume_terciles_mm3"], volume, side="right")
    ]
    rows = []
    reference = MetricReference(real, brain, label)
    for method, image in chain(fused_and_endpoints, remaining):
        metrics, fh = reference.evaluate(
            image, threshold=cfg["t_h"], delta=cfg["delta"], v_min=cfg["v_min"]
        )
        rows.append(
            {
                "case_id": case,
                "method": method,
                "lesion_volume_mm3": volume,
                "lesion_volume_stratum": stratum,
                **metrics,
            }
        )
        if method == "S_w1":
            uncertainty_rows = [
                {"case_id": case, **r}
                for r in uncertainty(
                    real,
                    image,
                    volumes["C"],
                    volumes["b"],
                    volumes["mc_var"],
                    brain,
                    fh,
                )
            ]
        elif method == "G-b":
            failure_row = {
                "case_id": case,
                **failure_proxies(real, image, data, volumes["b"], brain, fh),
            }
    result = rows, uncertainty_rows, failure_row
    if target:
        draft = target.with_suffix(".tmp")
        draft.write_text(json.dumps(result), encoding="utf-8")
        draft.replace(target)
    return result


def collect(results, total):
    metrics, uncertainty_rows, failure_rows = [], [], []
    for i, (case_rows, case_uncertainty, case_failure) in enumerate(results, 1):
        metrics.extend(case_rows)
        uncertainty_rows.extend(case_uncertainty)
        failure_rows.append(case_failure)
        if i % 5 == 0 or i in (1, total):
            print(f"{i}/{total} test cases scored", flush=True)
    return (
        pd.DataFrame(metrics),
        pd.DataFrame(uncertainty_rows),
        pd.DataFrame(failure_rows),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--delivery", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("results/test"))
    parser.add_argument("--proc", type=Path, default=Path("proc"))
    parser.add_argument("--split", type=Path, default=Path("data/split.json"))
    parser.add_argument("--config", type=Path, default=Path("configs/eval_frozen.yaml"))
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--cases", nargs="+", help="Select only fixed test IDs for cross-verification"
    )
    parser.add_argument(
        "--progress-dir", type=Path, help="Keep completed per-case scores for recovery"
    )
    args = parser.parse_args()
    cfg, cases, runs, config_hash = frozen_settings(args.config, args.split)
    manifest, evidence = staged_manifest(args.delivery, cfg, cases, runs, config_hash)
    selected = args.cases or cases
    if not set(selected) <= set(cases) or len(selected) != len(set(selected)):
        parser.error("Each requested case must be a unique ID in the frozen test split")
    if args.workers < 1:
        parser.error("--workers must be positive")
    for name in (
        "metrics_per_case.csv",
        "uncertainty_per_case.csv",
        "failure_scores_per_case.csv",
    ):
        if (args.out / name).exists():
            parser.error(
                f"{args.out / name} already exists. Choose a fresh output directory."
            )
    progress = args.progress_dir
    if progress:
        provenance = (
            f"{evidence['manifest_sha256']}:{config_hash}:{args.proc.resolve()}"
        )
        progress = progress / sha256(provenance.encode())
        progress.mkdir(parents=True, exist_ok=True)
    records = manifest["runs"]
    jobs = (
        (case, args.proc, args.delivery / "preds", runs, cfg, records, progress)
        for case in selected
    )
    if args.workers == 1:
        tables = collect(map(frozen_case, jobs), len(selected))
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            tables = collect(pool.map(frozen_case, jobs), len(selected))
    args.out.mkdir(parents=True, exist_ok=True)
    for table, name in zip(
        tables, ("metrics_per_case", "uncertainty_per_case", "failure_scores_per_case")
    ):
        table.to_csv(args.out / f"{name}.csv", index=False)
    (args.out / "verified_delivery.json").write_text(
        json.dumps(evidence, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
