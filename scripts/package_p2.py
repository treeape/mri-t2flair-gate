"""Verify and package the P2 prediction files, timing logs, and learning curves."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import median
from zipfile import ZIP_STORED, ZipFile

import matplotlib
import numpy as np

from src.data.dataset import VOLUME_SHAPE, read_case, split_cases
from src.train.p2_pilot import CONFIG

matplotlib.use("Agg")
from matplotlib import pyplot as plt


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_predictions(
    work_root: Path, proc_root: Path, case_ids: tuple[str, ...], keys_by_run: dict,
    split: str = "pilot_val",
) -> tuple[dict, list[Path]]:
    roots = {run: work_root / "preds" / run for run in keys_by_run}
    expected = {f"{case_id}.npz" for case_id in case_ids}
    inventory = {}
    paths = []
    for run, root in roots.items():
        meta = root / "run_meta.json"
        metadata = json.loads(meta.read_text())
        if (
            metadata["run_id"] != run
            or metadata["splits_exported"] != [split]
            or metadata["contract_version"] != "v1.0"
            or metadata["seed"] != 42
            or {path.name for path in (root / split).glob("*.npz")} != expected
        ):
            raise ValueError(f"{root}: invalid {split} inventory or metadata")
        paths.append(meta)
        inventory[run] = {"metadata": metadata, "cases": {}}
    for case_id in case_ids:
        case = read_case(proc_root, case_id, ("brain", "flair"))
        brain = case["brain"].astype(bool)
        target = case["flair"][brain].astype(np.float32)
        for run, root in roots.items():
            path = root / split / f"{case_id}.npz"
            with np.load(path, allow_pickle=False) as archive:
                if set(archive.files) != set(keys_by_run[run]):
                    raise ValueError(f"{path}: unexpected array keys")
                for key in keys_by_run[run]:
                    values = archive[key]
                    if (
                        values.shape != VOLUME_SHAPE
                        or values.dtype != np.float16
                        or not np.isfinite(values).all()
                        or np.any(values[~brain] != 0)
                    ):
                        raise ValueError(f"{path}: invalid {key} shape, dtype, values or mask")
                    if key == "b" and (values[brain].min() < 0.0009 or values[brain].max() > 7.4):
                        raise ValueError(f"{path}: invalid Laplace scale")
                    if key == "mc_var" and (values.min() < 0 or not values.any()):
                        raise ValueError(f"{path}: invalid MC dropout variance")
                prediction = archive[keys_by_run[run][0]][brain].astype(np.float32)
                mae = float(np.abs(prediction - target).mean())
            inventory[run]["cases"][case_id] = {
                "sha256": sha256(path),
                "bytes": path.stat().st_size,
                "brain_mae": mae,
            }
            paths.append(path)
    return inventory, paths


def learning_curves(histories: dict, path: Path) -> None:
    figure, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    for run, rows in histories.items():
        epochs = [int(row["epoch"]) for row in rows]
        axes[0, 0].plot(epochs, [float(row["brain_l1"]) for row in rows], ".-", label=run)
        axes[0, 1].plot(epochs, [float(row["pilot_val_brain_mae"]) for row in rows], ".-", label=run)
        if run.startswith("S_"):
            axes[1, 0].plot(epochs, [float(row["d_loss"]) for row in rows], ".-", label=run)
            axes[1, 1].plot(epochs, [float(row["g_adv"]) for row in rows], ".-", label=run)
    for axis, title in zip(axes.flat, (
        "Pilot train brain L1", "Pilot validation brain MAE",
        "PatchGAN discriminator LSGAN", "Generator adversarial loss",
    )):
        axis.set(xlabel="Epoch", ylabel=title)
        axis.legend(fontsize="small")
        axis.grid(alpha=0.2)
    figure.savefig(path, dpi=160)
    plt.close(figure)


def package(work_root: Path, proc_root: Path, split_file: Path, config: dict) -> Path:
    case_ids = split_cases(split_file, "pilot_val")
    keys_by_run = {
        "L1_t2_s42": ("x",),
        "C_t2_s42": ("mu", "b", "mc_var"),
        **{f"S_t2_w{weight}_s42": ("x",) for weight in config["gan_adv_weights"]},
        **{f"DNI_t2_w1_a{alpha}": ("x",) for alpha in config["dni_alphas"]},
    }
    if len(case_ids) != 10:
        raise ValueError("Expected ten pilot_val subjects")
    inventory, paths = verify_predictions(work_root, proc_root, case_ids, keys_by_run)
    histories = {}
    rates = {}
    for run in keys_by_run:
        if run.startswith("DNI_"):
            continue
        csv_path = work_root / "ckpt" / run / "epochs.csv"
        with csv_path.open() as stream:
            rows = list(csv.DictReader(stream))
        epochs = config["gan_epochs"] if run.startswith("S_") else config["regression_epochs"]
        if [int(row["epoch"]) for row in rows] != list(range(1, epochs + 1)):
            raise ValueError(f"{run}: incomplete loss history")
        histories[run] = rows
        paths.append(csv_path)
        rates[run] = {
            "median_train_slices_per_second": median(float(row["train_slices_per_second"]) for row in rows),
            "median_epoch_seconds": median(float(row["epoch_seconds"]) for row in rows),
            "train_seconds": sum(float(row["train_seconds"]) for row in rows),
        }
    train_slices = int(histories["C_t2_s42"][0]["train_slices"])
    for values in inventory.values():
        values["mean_brain_mae"] = sum(case["brain_mae"] for case in values["cases"].values()) / len(case_ids)
    report = work_root / "report"
    report.mkdir(exist_ok=True)
    verification = report / "verification.json"
    verification.write_text(json.dumps({
        "case_ids": list(case_ids),
        "train_slices": train_slices,
        "p3_projected_train_slices": round(train_slices * 338 / 40),
        "validation_slices": len(case_ids) * VOLUME_SHAPE[0],
        "prediction_count": len(keys_by_run) * len(case_ids),
        "split_sha256": sha256(split_file),
        "run_times": rates,
        "runs": inventory,
    }, indent=2) + "\n", encoding="utf-8")
    curves = report / "learning_curves.png"
    learning_curves(histories, curves)
    paths.extend((verification, curves))
    bundle = work_root / "20261203_A_to_B_P2_pilot_predictions.zip"
    staged = bundle.with_suffix(".zip.part")
    with ZipFile(staged, "w", compression=ZIP_STORED) as archive:
        for path in paths:
            relative = path.relative_to(work_root)
            if relative.parts[0] == "ckpt":
                relative = Path("logs", relative.parent.name + "_epochs.csv")
            archive.write(path, relative.as_posix())
    staged.replace(bundle)
    digest = sha256(bundle)
    bundle.with_suffix(".zip.sha256").write_text(f"{digest}  {bundle.name}\n", encoding="utf-8")
    print(f"{bundle.name}: {len(keys_by_run) * len(case_ids)} NPZ, {bundle.stat().st_size} bytes, SHA-256 {digest}")
    return bundle


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work_root", type=Path, required=True)
    parser.add_argument("--proc_root", type=Path, required=True)
    parser.add_argument("--split_json", type=Path, default=Path("data/split.json"))
    parser.add_argument("--config", type=Path, default=CONFIG)
    args = parser.parse_args()
    package(args.work_root, args.proc_root, args.split_json, json.loads(args.config.read_text()))


if __name__ == "__main__":
    main()
