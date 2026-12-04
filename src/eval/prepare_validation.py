"""Compute P3 calibration inputs from the fixed validation cohort."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import yaml

from src.data.dataset import split_cases
from src.eval.run_eval import pooled_threshold


def lesion_terciles(norm_csv, cases):
    with norm_csv.open(encoding="utf-8-sig", newline="") as stream:
        volumes = {}
        validation_ids = set(cases)
        for row in csv.DictReader(stream):
            case = row["case_id"]
            if case in validation_ids:
                count = int(row["n_lesion"])
                if case in volumes or count < 0:
                    raise ValueError(f"Invalid validation lesion count for {case}")
                volumes[case] = count
    if volumes.keys() != validation_ids:
        raise ValueError("Normalization CSV is missing validation cases")
    # proc_v1 voxels have a volume of 1 mm³.
    return np.quantile(list(volumes.values()), [1 / 3, 2 / 3], method="linear").tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/data.yaml"))
    parser.add_argument("--norm", type=Path, default=Path("data/norm_params.csv"))
    parser.add_argument(
        "--out", type=Path, default=Path("results/val/preparation.json")
    )
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_bytes())
    if (
        cfg["contract_version"],
        cfg["preprocess_version"],
        cfg["threshold_split"],
        cfg["threshold_percentile"],
    ) != ("v1.0", "proc_v1", "val", 99):
        raise ValueError("Expected full validation cohort P99 under contract v1.0")
    split = Path(cfg["split_json"])
    cases = split_cases(split, "val")
    monitor = split_cases(split, "val_monitor")
    if len(cases) != 73 or monitor != cases[:20]:
        raise ValueError(
            "Expected 73 validation cases and the first 20 for threshold review"
        )

    cutpoints = lesion_terciles(args.norm, cases)
    threshold, n_voxels = pooled_threshold(Path(cfg["proc_root"]), cases, 99)
    delta = cfg["delta"]
    settings = [
        {"id": "baseline", "t_h": threshold, "delta": delta},
        {"id": "t_h_low", "t_h": threshold * 0.8, "delta": delta},
        {"id": "t_h_high", "t_h": threshold * 1.2, "delta": delta},
        {"id": "delta_low", "t_h": threshold, "delta": delta * 0.8},
        {"id": "delta_high", "t_h": threshold, "delta": delta * 1.2},
    ]
    result = {
        "contract_version": "v1.0",
        "preprocess_version": "proc_v1",
        "status": "preliminary_until_G3",
        "cohort": "val",
        "case_count": len(cases),
        "split_sha256": hashlib.sha256(split.read_bytes()).hexdigest(),
        "threshold_percentile": 99,
        "threshold_n_voxels": n_voxels,
        "t_h": threshold,
        "delta": delta,
        "v_min": cfg["v_min"],
        "val_monitor": list(monitor),
        "lesion_volume_terciles_mm3": cutpoints,
        "sensitivity_settings": settings,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(
        f"{len(cases)} cases, {n_voxels:,} voxels, t_h={threshold:.8f}, terciles={cutpoints}"
    )


if __name__ == "__main__":
    main()
