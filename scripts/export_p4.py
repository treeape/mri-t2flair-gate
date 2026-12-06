"""Export the frozen P4 test predictions using the formal validation weights."""

import argparse
from datetime import datetime
import json
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile

import numpy as np
import torch

from scripts.stage_p3_inputs import sha256
from src.data.dataset import VOLUME_SHAPE, read_case
from src.infer.export_preds import export_predictions, frozen_test_plan


def checkpoint_name(run: str, conservative: str) -> str:
    if run == conservative:
        return "best.pt"
    if run.startswith("DNI_"):
        return "blend.pt"
    return "last.pt"


def run(group: str, inputs: Path, checkpoints: Path, work: Path, split: Path, config: Path,
        cu_per_hour: float = 0.0) -> None:
    approved, cases, provenance = frozen_test_plan(split, config)
    source = json.loads((inputs / "p4_inputs.json").read_bytes())
    expected_input = {
        **provenance,
        "split_sha256": approved["split_sha256"],
        "split": "test",
        "cases": list(cases),
    }
    if any(source.get(key) != value for key, value in expected_input.items()):
        raise ValueError("P4 input manifest differs from the frozen cohort")
    proc = inputs / "proc"
    if {path.stem for path in proc.glob("*.npz")} != set(cases):
        raise ValueError("Input directory differs from the fixed test cases")
    matched = approved["fusion"]["DNI"]["run_id"]
    c = approved["reference_runs"]["C"]
    hashes = approved["checkpoint_sha256"]
    run_ids = (matched,) if group == "dni" else tuple(run_id for run_id in hashes if run_id != matched)
    weight_paths = {run_id: checkpoints / run_id / checkpoint_name(run_id, c) for run_id in run_ids}
    for run_id, path in weight_paths.items():
        if sha256(path) != hashes[run_id]:
            raise ValueError(f"{run_id}: checkpoint SHA-256 differs from g3-freeze")

    gpu = group == "gpu"
    if gpu and not torch.cuda.is_available():
        raise ValueError("Use a CUDA runtime for the eight GPU validation configurations")
    torch.set_num_threads(min(4 if gpu else 6, torch.get_num_threads()))
    if gpu:
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True

    test = work / "preds"
    for run_id, path in weight_paths.items():
        torch.manual_seed(42)
        print(f"Exporting {run_id}", flush=True)
        export_predictions(
            run_id=run_id, split="test", keys=("mu", "b", "mc_var") if run_id == c else ("x",),
            proc_root=proc, pred_root=test, split_file=split, config=config, ckpt=path,
            device_name="cuda" if gpu else "cpu", batch_size=16 if gpu else 8,
            amp_dtype=torch.float16 if gpu else None,
            mc_passes=20 if run_id == c else 0, cu_per_hour=cu_per_hour,
        )

    records = {run_id: {} for run_id in run_ids}
    files = []
    for run_id in run_ids:
        directory = test / run_id
        meta_path = directory / "run_meta.json"
        meta = json.loads(meta_path.read_bytes())
        if (
            any(meta.get(key) != value for key, value in provenance.items())
            or meta["splits_exported"] != ["test"] or meta["ckpt_sha256"] != hashes[run_id]
            or datetime.fromisoformat(meta["created_at"]) <= datetime.fromisoformat(provenance["g3_freeze_time"])
        ):
            raise ValueError(f"{run_id}: frozen test metadata does not match")
        files.append(meta_path)
    for i, case in enumerate(cases, 1):
        brain = read_case(proc, case, ("brain",))["brain"]
        outside = brain == 0
        for run_id in run_ids:
            path = test / run_id / "test" / f"{case}.npz"
            keys = {"mu", "b", "mc_var"} if run_id == c else {"x"}
            with np.load(path, allow_pickle=False) as images:
                if set(images.files) != keys:
                    raise ValueError(f"Prediction keys differ: {path}")
                for key in keys:
                    array = images[key]
                    if array.shape != VOLUME_SHAPE or array.dtype != np.float16 or not np.isfinite(array).all() or np.any(array[outside]):
                        raise ValueError(f"Invalid output {key} in {path}")
            records[run_id][case] = {"bytes": path.stat().st_size, "sha256": sha256(path)}
            files.append(path)
        if i % 20 == 0 or i == len(cases):
            print(f"Verified the file format and checksums for {i}/{len(cases)} subjects.", flush=True)

    manifest = {
        **expected_input,
        "prediction_count": len(run_ids) * len(cases),
        "proc_v1_tar_sha256": source["proc_v1_tar_sha256"],
        "runs": records,
    }
    output = work / f"A_to_B_P4_test_{group}_predictions.zip"
    pending = output.with_suffix(".zip.part")
    with ZipFile(pending, "w", compression=ZIP_STORED) as archive:
        archive.writestr("verification.json", json.dumps(manifest, indent=2) + "\n")
        for path in files:
            archive.write(path, path.relative_to(work).as_posix())
    pending.replace(output)
    digest = sha256(output)
    output.with_suffix(".zip.sha256").write_text(f"{digest}  {output.name}\n", encoding="utf-8")
    print(f"{output}: {manifest['prediction_count']} test files, SHA-256 {digest}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", choices=("gpu", "dni"), required=True)
    for name in ("inputs", "checkpoints", "work"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--split", type=Path, default=Path("data/split.json"))
    parser.add_argument("--config", type=Path, default=Path("configs/eval_frozen.yaml"))
    parser.add_argument("--cu-per-hour", type=float, default=0.0)
    run(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
