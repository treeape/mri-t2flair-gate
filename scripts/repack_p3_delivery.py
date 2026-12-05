"""Validate the complete saved P3 predictions and rebuild the delivery archive on CPU."""

import argparse
import json
import math
from pathlib import Path
import shutil
from statistics import mean
from tempfile import TemporaryDirectory
import tarfile

from src.data.dataset import p3_cohorts
from src.train.p3_production import C, CONFIG, SEG, file_hash, gan_run, package_validation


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
    config = json.loads(CONFIG.read_text())
    runs = {
        C: ("best.pt", ("mu", "b", "mc_var")),
        **{gan_run(weight): ("last.pt", ("x",)) for weight in (1, 3, 0.3)},
        **{f"DNI_t2_w1_a{alpha}": ("blend.pt", ("x",)) for alpha in config["dni_alphas"]},
    }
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
    if file_hash(data) != data_hash:
        raise ValueError("The P3 input archive SHA-256 differs")
    split_hash = file_hash(split)
    output.mkdir(parents=True, exist_ok=True)
    with tarfile.open(data) as archive, TemporaryDirectory(dir=output, prefix="p3-reference-") as temp:
        manifest = json.load(archive.extractfile("p3_inputs.json"))
        if manifest["split_sha256"] != split_hash or tuple(manifest["val_cases"]) != val:
            raise ValueError("The saved input manifest differs from the formal validation split")
        proc = Path(temp)
        for case in val:
            member = archive.getmember(f"proc/{case}.npz")
            if not member.isfile():
                raise ValueError(f"{member.name}: expected a regular TAR member")
            with archive.extractfile(member) as source, (proc / f"{case}.npz").open("wb") as dest:
                shutil.copyfileobj(source, dest)
        return package_validation(
            work, proc, val, {run: keys for run, (_, keys) in runs.items()},
            seg, checkpoint_paths, split_hash, training_commit, export_commit,
            output_dir=output, packaging_commit=packaging_commit,
        )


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
    repack(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
