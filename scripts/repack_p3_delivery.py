"""Rebuild the P3 delivery, with optional inference for incomplete runs."""

import argparse
from contextlib import contextmanager
import json
import math
from pathlib import Path
import shutil
from statistics import mean
from tempfile import TemporaryDirectory
import tarfile
from zipfile import BadZipFile, ZipFile

from src.data.dataset import p3_cohorts
from src.train.p3_production import C, CONFIG, SEG, file_hash, gan_run, package_validation, run as run_p3


def formal_runs() -> dict[str, tuple[str, tuple[str, ...]]]:
    config = json.loads(CONFIG.read_text())
    return {
        C: ("best.pt", ("mu", "b", "mc_var")),
        **{gan_run(weight): ("last.pt", ("x",)) for weight in (1, 3, 0.3)},
        **{f"DNI_t2_w1_a{alpha}": ("blend.pt", ("x",)) for alpha in config["dni_alphas"]},
    }


@contextmanager
def validation_inputs(data: Path, data_hash: str, split: Path, val: tuple[str, ...], output: Path):
    if file_hash(data) != data_hash:
        raise ValueError("The P3 input archive SHA-256 differs")
    split_hash = file_hash(split)
    output.mkdir(parents=True, exist_ok=True)
    with tarfile.open(data) as archive, TemporaryDirectory(dir=output, prefix="p3-reference-") as temp:
        root = Path(temp)
        manifest = json.load(archive.extractfile("p3_inputs.json"))
        if manifest["split_sha256"] != split_hash or tuple(manifest["val_cases"]) != val:
            raise ValueError("The saved input manifest differs from the formal validation split")
        manifest_path = root / "p3_inputs.json"
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        proc = root / "proc"
        proc.mkdir()
        for case in val:
            member = archive.getmember(f"proc/{case}.npz")
            if not member.isfile():
                raise ValueError(f"{member.name}: expected a regular TAR member")
            with archive.extractfile(member) as source, (proc / f"{case}.npz").open("wb") as dest:
                shutil.copyfileobj(source, dest)
        yield proc, manifest_path, split_hash


def repack(
    data: Path,
    data_hash: str,
    work: Path,
    output: Path,
    training_commit: str,
    export_commit: str,
    packaging_commit: str,
    split: Path,
) -> Path:
    _, _, val = p3_cohorts(split)
    runs = formal_runs()
    checkpoint_paths = {
        run: work / "ckpt" / run / filename for run, (filename, _) in runs.items()
    }
    seg = work / "ckpt" / SEG
    expected_files = {f"{case}.npz" for case in val}
    missing = [
        path.relative_to(work).as_posix()
        for path in (*checkpoint_paths.values(), *(seg / name for name in ("best.pt", "val_dice.json", "run_meta.json")))
        if not path.is_file()
    ]
    for run in runs:
        root = work / "preds" / run
        meta_path = root / "run_meta.json"
        observed = {path.name for path in (root / "val").glob("*.npz")}
        missing.extend(f"preds/{run}/val/{name}" for name in sorted(expected_files - observed))
        if not meta_path.is_file():
            missing.append(f"preds/{run}/run_meta.json")
            continue
        metadata = json.loads(meta_path.read_text())
        if metadata["git_commit"] != export_commit or metadata["training_git_commit"] != training_commit:
            raise ValueError(f"{run}: saved prediction provenance differs")
    if missing:
        details = "\n".join(missing[:16])
        raise FileNotFoundError(f"Drive is missing {len(missing)} required files. First entries:\n{details}")

    seg_dice = json.loads((seg / "val_dice.json").read_text())
    seg_meta = json.loads((seg / "run_meta.json").read_text())
    weights_sha = file_hash(seg / "best.pt")
    if seg_dice["ckpt_sha256"] != weights_sha or seg_meta["ckpt_sha256"] != weights_sha:
        raise ValueError("SEG weights differ from the saved evaluation")
    if seg_meta["git_commit"] != training_commit or seg_meta["assessment_git_commit"] != export_commit:
        raise ValueError("SEG evaluation provenance differs")
    scores = seg_dice["case_dice"]
    if set(scores) != set(val) or not all(0 <= value <= 1 for value in scores.values()):
        raise ValueError("Expected one SEG Dice score per formal validation case")
    dice = mean(scores.values())
    if not math.isclose(dice, seg_dice["mean_dice"], abs_tol=1e-12):
        raise ValueError("SEG mean Dice differs from the per-case results")
    print(f"Found {len(val) * len(runs)} saved predictions and SEG Dice {dice:.5f}. "
          "Checking file contents before packaging.", flush=True)
    with validation_inputs(data, data_hash, split, val, output) as (proc, _, split_hash):
        return package_validation(
            work, proc, val, {run: keys for run, (_, keys) in runs.items()},
            seg, checkpoint_paths, split_hash, training_commit, export_commit,
            output_dir=output, packaging_commit=packaging_commit,
        )


def intact_archive(path: Path) -> bool:
    try:
        with ZipFile(path) as archive:
            return archive.testzip() is None
    except (BadZipFile, OSError, ValueError):
        return False


def saved_run_problem(
    work: Path, run_id: str, filename: str, val: tuple[str, ...], training_commit: str, export_commit: str,
) -> str | None:
    saved = work / "preds" / run_id
    available = {path.stem for path in (saved / "val").glob("*.npz")}
    missing = set(val) - available
    if missing:
        return f"{len(missing)} validation cases missing"
    if available != set(val):
        return "unexpected validation cases"
    weights = work / "ckpt" / run_id / filename
    if not weights.is_file():
        return "export weights missing"
    try:
        metadata = json.loads((saved / "run_meta.json").read_text())
        expected = {
            "run_id": run_id, "git_commit": export_commit, "training_git_commit": training_commit,
            "splits_exported": ["val"], "contract_version": "v1.0", "seed": 42,
            "ckpt_sha256": file_hash(weights),
        }
        if any(metadata.get(key) != value for key, value in expected.items()):
            return "saved run metadata differs from the formal export"
    except (OSError, ValueError):
        return "saved run metadata unreadable"
    for case in val:
        if not intact_archive(saved / "val" / f"{case}.npz"):
            return f"{case} prediction archive is damaged"
    return None


def repair_and_repack(
    data: Path, data_hash: str, work: Path, output: Path, training_commit: str, export_commit: str,
    packaging_commit: str, split: Path, cu_per_hour: float, device: str = "cuda",
) -> Path:
    _, _, val = p3_cohorts(split)
    runs = formal_runs()
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output, prefix="p3-repair-") as temp:
        staged = Path(temp)
        for subdir in ("ckpt", "preds"):
            (staged / subdir).mkdir()
        if (work / "sessions").is_dir():
            (staged / "sessions").symlink_to((work / "sessions").resolve(), target_is_directory=True)
        selected_files = {
            "latest.pt", "best.pt", "best.pending.pt", "last.pt", "last.pending.pt",
            "blend.pt", "epochs.csv", "val_dice.json", "run_meta.json",
        }
        for run_id in (*runs, SEG):
            dest = staged / "ckpt" / run_id
            dest.mkdir()
            existing = work / "ckpt" / run_id
            for path in existing.iterdir() if existing.is_dir() else ():
                if path.name not in selected_files or not path.is_file():
                    continue
                if path.name == "blend.pt" and not intact_archive(path):
                    print(f"{run_id}: recreating a damaged blend checkpoint", flush=True)
                    continue
                (dest / path.name).symlink_to(path.resolve())
        for run_id, (filename, _) in runs.items():
            issue = saved_run_problem(work, run_id, filename, val, training_commit, export_commit)
            if not (staged / "ckpt" / run_id / filename).is_file():
                issue = issue or "export weights unavailable"
            if issue is None:
                (staged / "preds" / run_id).symlink_to((work / "preds" / run_id).resolve(), target_is_directory=True)
                print(f"{run_id}: reusing all {len(val)} saved predictions", flush=True)
            else:
                print(f"{run_id}: regenerating the run ({issue})", flush=True)
        with validation_inputs(data, data_hash, split, val, output) as (proc, manifest, _):
            run_p3(argparse.Namespace(
                step="export", source_commit=packaging_commit, training_commit=training_commit,
                split_file=split, input_manifest=manifest, input_sha256=data_hash,
                proc_root=proc, work_root=staged, cache_root=staged / "cache",
                device=device, cu_per_hour=cu_per_hour, with_w03=True,
            ))
        filename = "A_to_B_P3_val_predictions.zip"
        for name in (filename, filename + ".sha256", "verification.json"):
            (staged / name).replace(output / name)
        return output / filename


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--data-sha256", dest="data_hash", required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--training-commit", required=True)
    parser.add_argument("--export-commit", required=True)
    parser.add_argument("--packaging-commit", required=True)
    parser.add_argument("--split", type=Path, default=Path("data/split.json"))
    parser.add_argument("--repair-missing", action="store_true")
    parser.add_argument("--cu-per-hour", type=float, default=0.0)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = vars(parser.parse_args())
    repair = args.pop("repair_missing")
    if repair:
        repair_and_repack(**args)
    else:
        args.pop("cu_per_hour")
        args.pop("device")
        repack(**args)


if __name__ == "__main__":
    main()
