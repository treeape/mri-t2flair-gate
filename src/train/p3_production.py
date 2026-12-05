"""Run one formal P3 job using the G2 training and validation cohorts."""

import argparse
from datetime import datetime, timezone
from hashlib import file_digest
import json
import math
from pathlib import Path
import re
from statistics import mean
from time import perf_counter
from zipfile import ZIP_STORED, ZipFile

import numpy as np
import torch

from scripts.package_p2 import verify_predictions
from src.data.dataset import SliceDataset, p3_cohorts, read_case
from src.infer.dni import interpolate
from src.infer.export_preds import _git_commit, _lock_run, export_predictions
from src.infer.seg_infer import load_weights, predict_mask
from src.train.p2_pilot import configure_device, fit, recover_selection, save_checkpoint
from src.train.segmentation import case_dice, fit_seg, load_seg_checkpoint


CONFIG = Path("configs/p3_production.json")
C = "C_t2_s42"
SEG = "SEG_flair_s42"
GAN_WEIGHTS = {"S_w1": 1, "S_w3": 3, "S_w0.3": 0.3}


def file_hash(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def write_json(path: Path, value: dict) -> None:
    staged = path.with_suffix(".json.part")
    staged.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    staged.replace(path)


def gan_run(weight: float) -> str:
    return f"S_t2_w{weight}_s42"


def completed_weights(
    directory: Path, filename: str, expected_epochs: int, signature: dict,
) -> tuple[Path, list[dict]]:
    latest = directory / "latest.pt"
    if not latest.is_file():
        raise ValueError(f"{directory.name} must finish training first")
    if signature["run_id"] == SEG:
        checkpoint = load_seg_checkpoint(latest)
    else:
        checkpoint = torch.load(latest, map_location="cpu", weights_only=True)
    if checkpoint["signature"] != signature:
        raise ValueError(f"{directory.name}: training provenance differs")
    history = checkpoint["history"]
    if [row["epoch"] for row in history] != list(range(1, expected_epochs + 1)):
        raise ValueError(f"{directory.name}: expected {expected_epochs} complete epochs")
    selected = directory / filename
    epoch = checkpoint["selected_epoch"]
    recover_selection(selected, epoch)
    if torch.load(selected, map_location="cpu", weights_only=True)["epoch"] != epoch:
        raise ValueError(f"{selected}: does not match the selected training epoch")
    return selected, history


def assess_segmenter(
    checkpoint: Path,
    history: list[dict],
    proc_root: Path,
    val: tuple[str, ...],
    config: dict,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    directory: Path,
    signature: dict,
    cu_per_hour: float,
    assessment_commit: str,
) -> dict:
    digest = file_hash(checkpoint)
    report_path = directory / "val_dice.json"
    meta_path = directory / "run_meta.json"
    if report_path.is_file() and meta_path.is_file():
        previous = json.loads(report_path.read_text())
        if previous["ckpt_sha256"] == digest and set(previous["case_dice"]) == set(val):
            return previous
    start = perf_counter()
    model = load_weights(checkpoint, device)
    per_case = {}
    for case in val:
        arrays = read_case(proc_root, case, ("flair", "brain", "label"))
        per_case[case] = case_dice(model, arrays, device, config["batch_size"], amp_dtype)
    dice = mean(per_case.values())
    cpu = torch.device("cpu")
    model = load_weights(checkpoint, cpu)
    for case in val[:2]:
        arrays = read_case(proc_root, case, ("flair", "brain"))
        mask = predict_mask(model, arrays["flair"], arrays["brain"], cpu, 8)
        if mask.dtype != np.uint8 or np.any(mask[arrays["brain"] == 0]):
            raise ValueError(f"SEG CPU check failed for {case}")
    report = {
        "ckpt_sha256": digest,
        "case_dice": per_case,
        "mean_dice": dice,
        "target_dice": config["seg_val_min_dice"],
        "meets_target": dice >= config["seg_val_min_dice"],
        "cpu_checked_cases": list(val[:2]),
    }
    hours = (sum(row["epoch_seconds"] for row in history) + perf_counter() - start) / 3600
    meta = {
        "run_id": SEG, "contract_version": "v1.0", "git_commit": signature["git_commit"],
        "assessment_git_commit": assessment_commit,
        "config": CONFIG.as_posix(), "ckpt_path": str(checkpoint), "ckpt_sha256": digest,
        "epoch": max(history, key=lambda row: row["val_monitor_dice"])["epoch"], "seed": config["seed"],
        "gpu": history[-1]["device"], "wall_time_h": hours,
        "cu_used": sum(row["cu_estimate"] for row in history) + (perf_counter() - start) / 3600 * cu_per_hour,
        "splits_exported": [], "created_at": datetime.now(timezone.utc).isoformat(),
    }
    write_json(meta_path, meta)
    write_json(report_path, report)
    print(f"SEG real FLAIR val Dice {dice:.5f} over {len(val)} subjects.", flush=True)
    return report


def package_validation(
    work: Path, proc: Path, val: tuple[str, ...], keys: dict, seg_dir: Path,
    ckpt_paths: dict[str, Path], split_sha256: str,
    training_commit: str, export_commit: str,
    *, output_dir: Path | None = None, packaging_commit: str | None = None,
) -> Path:
    inventory, paths = verify_predictions(work, proc, val, keys, split="val")
    for run, data in inventory.items():
        if data["metadata"]["ckpt_sha256"] != file_hash(ckpt_paths[run]):
            raise ValueError(f"{run}: prediction export and checkpoint differ")
    output = work if output_dir is None else output_dir
    output.mkdir(parents=True, exist_ok=True)
    report_path = output / "verification.json"
    seg_report = json.loads((seg_dir / "val_dice.json").read_text())
    report = {
        "case_ids": list(val),
        "split_sha256": split_sha256,
        "training_git_commit": training_commit,
        "export_git_commit": export_commit,
        "prediction_count": len(val) * len(keys),
        "segmentation": seg_report,
        "runs": inventory,
    }
    if packaging_commit is not None:
        report["packaging_git_commit"] = packaging_commit
    write_json(report_path, report)
    paths.extend((seg_dir / "run_meta.json", seg_dir / "best.pt", seg_dir / "val_dice.json"))
    for run in (*keys, SEG):
        logs = work / "ckpt" / run / "epochs.csv"
        if logs.is_file():
            paths.append(logs)
    paths.extend(path for path in sorted((work / "sessions").glob("*.json"))
                 if json.loads(path.read_text())["status"] != "running")
    bundle = output / "A_to_B_P3_val_predictions.zip"
    staged = bundle.with_suffix(".zip.part")
    with ZipFile(staged, "w", compression=ZIP_STORED) as archive:
        archive.write(report_path, "verification.json")
        for path in paths:
            archive.write(path, path.relative_to(work).as_posix())
    staged.replace(bundle)
    digest = file_hash(bundle)
    bundle.with_suffix(".zip.sha256").write_text(f"{digest}  {bundle.name}\n", encoding="utf-8")
    print(f"P3 validation complete. {bundle.name}: {len(val) * len(keys)} NPZ, SHA-256 {digest}", flush=True)
    return bundle


def run(args: argparse.Namespace) -> None:
    config = json.loads(CONFIG.read_text())
    source_commit = args.source_commit or _git_commit()
    training_commit = args.training_commit or source_commit
    split_hash = file_hash(args.split_file)
    train, monitor, val = p3_cohorts(args.split_file)
    inputs = json.loads(args.input_manifest.read_text())
    if inputs["split_sha256"] != split_hash or any(
        tuple(inputs[f"{name}_cases"]) != cases
        for name, cases in (("train", train), ("monitor", monitor), ("val", val))
    ):
        raise ValueError("P3 inputs differ from the G2 split")
    device = torch.device(args.device)
    amp_dtype = configure_device(device)
    ckpt = args.work_root / "ckpt"
    pred = args.work_root / "preds"
    provenance = {
        "git_commit": training_commit, "split_sha256": split_hash, "config": config,
        "input_sha256": args.input_sha256, "validation_split": "val_monitor",
    }

    def selected(run_id: str, c_best: Path | None = None) -> tuple[Path, list[dict]]:
        signature = {**provenance, "run_id": run_id}
        if c_best:
            signature["c_best_sha256"] = file_hash(c_best)
        if run_id == C:
            filename, epochs = "best.pt", config["regression_epochs"]
        elif run_id == SEG:
            filename, epochs = "best.pt", config["seg_epochs"]
        else:
            filename, epochs = "last.pt", config["gan_epochs"]
        return completed_weights(ckpt / run_id, filename, epochs, signature)

    if args.step == "export":
        c_best, c_history = selected(C)
        s1, s1_history = selected(gan_run(1), c_best)
        s3, s3_history = selected(gan_run(3), c_best)
        seg, seg_history = selected(SEG)
        report = assess_segmenter(
            seg, seg_history, args.proc_root, val, config, device, amp_dtype,
            ckpt / SEG, provenance, args.cu_per_hour, source_commit,
        )
        print(f"SEG val Dice {report['mean_dice']:.5f}; G3 target met={report['meets_target']}", flush=True)
        runs = {
            C: (c_best, c_history, ("mu", "b", "mc_var")),
            gan_run(1): (s1, s1_history, ("x",)),
            gan_run(3): (s3, s3_history, ("x",)),
        }
        if args.with_w03:
            s03, s03_history = selected(gan_run(0.3), c_best)
            runs[gan_run(0.3)] = (s03, s03_history, ("x",))
        c = torch.load(c_best, map_location="cpu", weights_only=True)
        s = torch.load(s1, map_location="cpu", weights_only=True)
        endpoint_hashes = {"c_sha256": file_hash(c_best), "s_w1_sha256": file_hash(s1)}
        for alpha in config["dni_alphas"]:
            run_id = f"DNI_t2_w1_a{alpha}"
            directory = ckpt / run_id
            directory.mkdir(parents=True, exist_ok=True)
            blend = directory / "blend.pt"
            if blend.is_file():
                old = torch.load(blend, map_location="cpu", weights_only=True)
                if old.get("endpoints") != endpoint_hashes or old.get("alpha") != alpha:
                    raise ValueError(f"{blend}: DNI endpoints or alpha changed")
            else:
                save_checkpoint({
                    "model": interpolate(c["model"], s["model"], alpha),
                    "epoch": s["epoch"], "c_epoch": c["epoch"],
                    "endpoints": endpoint_hashes, "alpha": alpha,
                }, blend)
            runs[run_id] = (blend, [], ("x",))
        for run_id, (checkpoint, history, keys) in runs.items():
            root = pred / run_id
            meta = root / "run_meta.json"
            if meta.exists():
                previous = json.loads(meta.read_text())
                names = {path.stem for path in (root / "val").glob("*.npz")}
                if names == set(val) and previous["ckpt_sha256"] == file_hash(checkpoint):
                    print(f"{run_id}: val already exported", flush=True)
                    continue
                raise ValueError(f"{root}: existing predictions differ from the formal run")
            torch.manual_seed(config["seed"])
            export_predictions(
                run_id=run_id, split="val", keys=keys, proc_root=args.proc_root, pred_root=pred,
                split_file=args.split_file, ckpt=checkpoint, config=CONFIG, device_name=args.device,
                batch_size=config["batch_size"], mc_passes=config["mc_passes"] if "mc_var" in keys else 0,
                amp_dtype=amp_dtype, source_commit=source_commit,
                training_commit=training_commit,
                training_hours=sum(row["epoch_seconds"] for row in history) / 3600,
                cu_used=sum(row["cu_estimate"] for row in history), cu_per_hour=args.cu_per_hour,
            )
            print(f"{run_id}: exported {len(val)} val subjects", flush=True)
        package_validation(
            args.work_root, args.proc_root, val, {run: result[2] for run, result in runs.items()},
            ckpt / SEG, {run: result[0] for run, result in runs.items()}, split_hash,
            training_commit, source_commit,
        )
        return

    is_seg = args.step == "SEG"
    c_best = None
    if args.step in GAN_WEIGHTS:
        c_best, _ = selected(C)
    dataset = SliceDataset(
        args.proc_root, train, args.cache_root, augment=True,
        modalities="flair" if is_seg else "t2", target_key="label" if is_seg else "flair",
    )
    if len(dataset) != inputs["train_eligible_slices"] or {case for case, _ in dataset.index} != set(train):
        raise ValueError("The formal training slices differ from the verified input manifest")
    keys = ("flair", "brain", "label") if is_seg else ("t2", "flair", "brain")
    validation = [read_case(args.proc_root, case, keys) for case in monitor]
    print(f"P3 {args.step}: {len(train)} train, {len(dataset)} slices, {len(monitor)} val monitor", flush=True)
    if is_seg:
        fit_seg(
            dataset, validation, config, device, amp_dtype, ckpt / SEG, args.workers,
            args.cu_per_hour, {**provenance, "run_id": SEG},
        )
        return
    weight = GAN_WEIGHTS.get(args.step, 0)
    run_id = gan_run(weight) if weight else C
    fit(
        run_id, "S" if weight else "C", dataset, validation, config, device, amp_dtype,
        ckpt / run_id, args.workers, args.cu_per_hour, source_commit, split_hash,
        c_best=c_best, adv_weight=weight, validation_split="val_monitor", input_sha256=args.input_sha256,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("C", "S_w1", "SEG", "S_w3", "S_w0.3", "export"))
    parser.add_argument("--proc_root", type=Path, required=True)
    parser.add_argument("--input_manifest", type=Path, required=True)
    parser.add_argument("--input_sha256", required=True)
    parser.add_argument("--work_root", type=Path, required=True)
    parser.add_argument("--cache_root", type=Path, required=True)
    parser.add_argument("--split_json", dest="split_file", type=Path, default=Path("data/split.json"))
    parser.add_argument("--device", choices=("cuda", "cpu", "mps"), default="cuda")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--cu_per_hour", type=float, default=0.0)
    parser.add_argument("--source_commit")
    parser.add_argument("--training_commit", help="Original training commit for a recovery export")
    parser.add_argument("--with_w03", action="store_true")
    args = parser.parse_args()
    if not re.fullmatch(r"[0-9a-f]{64}", args.input_sha256):
        parser.error("input_sha256 must be the verified P3 archive SHA-256")
    if args.training_commit and (
        args.step != "export" or not re.fullmatch(r"[0-9a-f]{40}", args.training_commit)
    ):
        parser.error("training_commit must be a full Git SHA and is available for export only")
    if args.workers < 0 or not math.isfinite(args.cu_per_hour) or args.cu_per_hour < 0:
        parser.error("workers and cu_per_hour must be nonnegative")
    args.work_root.mkdir(parents=True, exist_ok=True)
    with _lock_run(args.work_root / ".p3.lock"):
        run(args)


if __name__ == "__main__":
    main()
