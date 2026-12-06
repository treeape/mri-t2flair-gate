"""Export identity or U-Net predictions in the v1.0 format."""

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch

from src.data.dataset import MODALITIES, VOLUME_SHAPE, read_case, split_cases, stack_slices
from src.infer.mc_dropout import mean_variance
from src.models.unet import UNet


P1_SPLITS = ("pilot_val", "val")
EXPORT_SPLITS = (*P1_SPLITS, "test")
REPO_ROOT = Path(__file__).resolve().parents[2]
FREEZE_REF = "refs/tags/g3-freeze"


@contextmanager
def _lock_run(path: Path):
    with path.open("a+b") as lock:
        if os.name == "nt":
            import msvcrt

            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl

            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        yield


def _git_commit() -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()


def frozen_test_plan(split_file: Path, config: Path | None) -> tuple[dict, tuple[str, ...], dict]:
    """Resolve and verify the signed test cohort and weight inventory before reading inputs."""
    import yaml

    try:
        tag_oid = subprocess.check_output(
            ["git", "rev-parse", "--verify", "--quiet", f"{FREEZE_REF}^{{tag}}"], cwd=REPO_ROOT, text=True,
        ).strip()
        commit = subprocess.check_output(
            ["git", "rev-parse", f"{tag_oid}^{{commit}}"], cwd=REPO_ROOT, text=True,
        ).strip()
        subprocess.run(["git", "merge-base", "--is-ancestor", commit, "HEAD"], cwd=REPO_ROOT, check=True)
        tag_time = subprocess.check_output(
            ["git", "for-each-ref", "--format=%(taggerdate:unix)", FREEZE_REF], cwd=REPO_ROOT, text=True,
        ).strip()
        frozen = subprocess.check_output(["git", "show", f"{commit}:configs/eval_frozen.yaml"], cwd=REPO_ROOT)
        frozen_split = subprocess.check_output(["git", "show", f"{commit}:data/split.json"], cwd=REPO_ROOT)
    except subprocess.CalledProcessError as error:
        raise ValueError("Test export requires an annotated g3-freeze tag in the current history") from error

    if not tag_time or datetime.now(timezone.utc).timestamp() <= int(tag_time):
        raise ValueError("Test export must take place after the G3 freeze timestamp")
    if config is None or Path(config).read_bytes() != frozen:
        raise ValueError("Test export requires the exact configuration at g3-freeze")
    if Path(split_file).read_bytes() != frozen_split:
        raise ValueError("Test split differs from the G3 freeze")
    approved = yaml.safe_load(frozen)
    cases = split_cases(split_file, "test")
    if (
        approved["g3_status"] != "frozen"
        or not approved["frozen_on"]
        or len(cases) != 73
        or hashlib.sha256(frozen_split).hexdigest() != approved["split_sha256"]
        or hashlib.sha256(",".join(sorted(cases)).encode()).hexdigest() != approved["test_ids_sha256"]
    ):
        raise ValueError("G3 does not specify a frozen, verified 73-case test cohort")
    provenance = {
        "g3_freeze_commit": commit,
        "g3_freeze_tag_sha": tag_oid,
        "g3_freeze_time": datetime.fromtimestamp(int(tag_time), timezone.utc).isoformat(),
        "eval_config_sha256": hashlib.sha256(frozen).hexdigest(),
        "test_ids_sha256": approved["test_ids_sha256"],
    }
    return approved, cases, provenance


@torch.inference_mode()
def _predict(
    model: UNet,
    volumes: tuple[np.ndarray, ...],
    keys: tuple[str, ...],
    batch_size: int,
    device: torch.device,
    mc_passes: int = 0,
    amp_dtype: torch.dtype | None = None,
) -> dict[str, np.ndarray]:
    outputs = {key: np.empty(VOLUME_SHAPE, dtype=np.float32) for key in keys}
    for start in range(0, VOLUME_SHAPE[0], batch_size):
        stop = min(start + batch_size, VOLUME_SHAPE[0])
        inputs = torch.from_numpy(stack_slices(volumes, range(start, stop))).to(device)
        if device.type == "cuda":
            inputs = inputs.contiguous(memory_format=torch.channels_last)
        with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            prediction = model(inputs).float()
            for key, result in outputs.items():
                if key == "mc_var":
                    values = mean_variance(model, inputs, mc_passes)
                elif key == "b":
                    values = prediction[:, 1].clamp(-7, 2).exp()
                else:
                    values = prediction[:, 0]
                result[start:stop] = values.cpu().numpy()
    return outputs


def export_predictions(
    *,
    run_id: str,
    split: str,
    keys: tuple[str, ...],
    proc_root: Path,
    pred_root: Path,
    split_file: Path,
    modalities: str = "t2",
    ckpt: Path | None = None,
    config: Path | None = None,
    epoch: int | None = None,
    device_name: str = "cpu",
    batch_size: int = 8,
    cu_used: float = 0.0,
    mc_passes: int = 0,
    amp_dtype: torch.dtype | None = None,
    source_commit: str | None = None,
    training_commit: str | None = None,
    training_hours: float = 0.0,
    cu_per_hour: float = 0.0,
) -> Path:
    if split not in EXPORT_SPLITS:
        raise ValueError(f"Unknown export split: {split}")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", run_id):
        raise ValueError(f"Invalid run ID: {run_id!r}")
    if not keys or set(keys) - {"x", "mu", "b", "mc_var"} or len(keys) != len(set(keys)):
        raise ValueError("Choose distinct prediction keys from x, mu, b, mc_var")
    if (mc_passes == 0 and "mc_var" in keys) or (mc_passes and (mc_passes < 2 or "mc_var" not in keys)):
        raise ValueError("Exporting mc_var requires at least two MC passes")
    if batch_size < 1 or (epoch is not None and epoch < 0):
        raise ValueError("Batch size must be positive and epoch must be nonnegative")
    if any(not math.isfinite(value) or value < 0 for value in (cu_used, training_hours, cu_per_hour)):
        raise ValueError("Training time, CU usage, and CU rate must be finite and nonnegative")

    test = split == "test"
    if test:
        approved, case_ids, provenance = frozen_test_plan(split_file, config)
        expected_checkpoint = approved["checkpoint_sha256"].get(run_id)
        expected_keys = {"mu", "b", "mc_var"} if run_id == approved["reference_runs"]["C"] else {"x"}
        matched_dni = run_id == approved["fusion"]["DNI"]["run_id"]
        expected_runtime = ("cpu", None, 8) if matched_dni else ("cuda", torch.float16, 16)
        if (
            expected_checkpoint is None
            or modalities != "t2"
            or set(keys) != expected_keys
            or mc_passes != (20 if "mc_var" in expected_keys else 0)
            or (device_name, amp_dtype, batch_size) != expected_runtime
        ):
            raise ValueError("Test run, input, keys, or precision differ from the formal validation export")
    else:
        case_ids = split_cases(split_file, split)
    model = None
    checkpoint_sha = ""
    input_keys = MODALITIES[modalities]
    device = torch.device(device_name)
    if run_id == "DUMMY_identity":
        if split != "pilot_val" or keys != ("x",) or ckpt is not None or device.type != "cpu":
            raise ValueError("DUMMY_identity uses pilot_val, key x, and CPU without weights")
        if len(case_ids) < 3:
            raise ValueError("DUMMY_identity needs the first three pilot_val cases")
        case_ids = case_ids[:3]
        input_keys = ("t2",)
    else:
        if ckpt is None:
            raise ValueError("A trained run requires --ckpt")
        checkpoint = Path(ckpt).read_bytes()
        checkpoint_sha = hashlib.sha256(checkpoint).hexdigest()
        if test and checkpoint_sha != expected_checkpoint:
            raise ValueError(f"{run_id}: checkpoint SHA-256 differs from the G3 freeze")
        payload = torch.load(io.BytesIO(checkpoint), map_location="cpu", weights_only=True)
        if not isinstance(payload, dict):
            raise ValueError(f"{ckpt}: expected a state dict or a model checkpoint")
        state = payload.get("model", payload)
        if epoch is None:
            epoch = int(payload.get("epoch", 0))
        model = UNet(in_channels=3 * len(input_keys)).to(device)
        model.load_state_dict(state)
        if device.type == "cuda":
            model.to(memory_format=torch.channels_last)
        model.eval()

    start = perf_counter()
    run_root = Path(pred_root) / run_id
    destination = run_root / split
    run_root.mkdir(parents=True, exist_ok=True)
    meta_path = run_root / "run_meta.json"
    model_metadata = {
        "run_id": run_id,
        "contract_version": "v1.0",
        "git_commit": source_commit if source_commit is not None else _git_commit(),
        "config": str(config) if config is not None else "",
        "ckpt_path": str(ckpt) if ckpt is not None else "",
        "ckpt_sha256": checkpoint_sha,
        "epoch": epoch or 0,
        "seed": 42,
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else device.type.upper(),
    }
    if mc_passes:
        model_metadata["mc_passes"] = mc_passes
    if training_commit is not None:
        model_metadata["training_git_commit"] = training_commit
    if test:
        model_metadata.update(provenance, precision="float16" if amp_dtype else "float32")
    with _lock_run(run_root / ".export.lock"):
        previous = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        mismatched = [key for key, value in model_metadata.items() if previous.get(key) != value]
        if previous and mismatched:
            raise ValueError(f"{meta_path}: run configuration differs in {', '.join(mismatched)}")
        splits = list(previous.get("splits_exported", []))
        for previous_split in splits:
            if previous_split not in EXPORT_SPLITS:
                raise ValueError(f"{meta_path}: incompatible export history")
            example = next((run_root / previous_split).glob("*.npz"), None)
            if example is None:
                raise ValueError(f"{meta_path}: {previous_split} has no prediction files")
            with np.load(example, allow_pickle=False) as archive:
                if set(archive.files) != set(keys):
                    raise ValueError(f"{example}: run already uses different prediction keys")
        expected_names = {f"{case_id}.npz" for case_id in case_ids}
        if any(path.name not in expected_names for path in destination.glob("*.npz")):
            raise ValueError(f"{destination}: contains predictions outside the requested case list")
        if test and split in splits:
            if {path.name for path in destination.glob("*.npz")} != expected_names:
                raise ValueError(f"{destination}: the published test export is incomplete")
            return destination
        with TemporaryDirectory(prefix=f".{split}-", dir=run_root) as directory:
            scratch = Path(directory)
            staged = scratch / "cases"
            staged.mkdir()
            for i, case_id in enumerate(case_ids, 1):
                arrays = read_case(proc_root, case_id, (*input_keys, "brain"))
                if model is None:
                    predictions = {"x": arrays["t2"]}
                else:
                    inputs = tuple(arrays[key] for key in input_keys)
                    predictions = _predict(model, inputs, keys, batch_size, device, mc_passes, amp_dtype)
                masked = {
                    key: np.where(arrays["brain"], values, 0).astype(np.float16)
                    for key, values in predictions.items()
                }
                if not all(np.isfinite(values).all() for values in masked.values()):
                    raise ValueError(f"{case_id}: non-finite values in masked predictions")
                np.savez_compressed(staged / f"{case_id}.npz", **masked)
                if test and (i % 10 == 0 or i == len(case_ids)):
                    print(f"{run_id}: {i}/{len(case_ids)} test predictions", flush=True)

            if destination.exists():
                for filename in expected_names:
                    os.replace(staged / filename, destination / filename)
            else:
                staged.rename(destination)
            if split not in splits:
                splits.append(split)
            export_hours = (perf_counter() - start) / 3600
            metadata = {
                **model_metadata,
                "wall_time_h": previous.get("wall_time_h", training_hours) + export_hours,
                "cu_used": previous.get("cu_used", 0.0) + cu_used + export_hours * cu_per_hour,
                "splits_exported": splits,
                "created_at": previous.get("created_at", datetime.now(timezone.utc).isoformat()),
            }
            staged_meta = scratch / "run_meta.json"
            staged_meta.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
            os.replace(staged_meta, meta_path)
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run_id", required=True)
    parser.add_argument("--split", choices=P1_SPLITS, required=True)
    parser.add_argument("--keys", required=True, help="Comma-separated arrays, such as x or mu,b")
    parser.add_argument("--proc_root", type=Path, required=True)
    parser.add_argument("--pred_root", type=Path, default=Path("preds"))
    parser.add_argument("--split_json", dest="split_file", type=Path, default=Path("data/split.json"))
    parser.add_argument("--modalities", choices=MODALITIES, default="t2")
    parser.add_argument("--ckpt", type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--epoch", type=int)
    parser.add_argument("--device", dest="device_name", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--cu_used", type=float, default=0.0)
    args = parser.parse_args()
    args.keys = tuple(key.strip() for key in args.keys.split(","))
    if args.device_name == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    try:
        destination = export_predictions(**vars(args))
    except (OSError, ValueError, RuntimeError) as error:
        parser.error(str(error))
    print(f"Exported {len(list(destination.glob('*.npz')))} cases to {destination}")


if __name__ == "__main__":
    main()
