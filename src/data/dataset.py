"""Load proc_v1 volumes and form 2.5D training examples."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Iterable, Sequence
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch.utils.data import Dataset


VOLUME_SHAPE = (155, 240, 240)
MODALITIES = {"t2": ("t2",), "t2t1": ("t2", "t1")}
PROC_DTYPES = {
    "flair": np.dtype("float16"),
    "t1": np.dtype("float16"),
    "t2": np.dtype("float16"),
    "label": np.dtype("uint8"),
    "brain": np.dtype("uint8"),
}


def _valid_case_id(value: object) -> bool:
    return isinstance(value, str) and re.fullmatch(r"BRATS_[0-9]+", value) is not None


def split_cases(split_file: Path, split: str) -> tuple[str, ...]:
    manifest = json.loads(Path(split_file).read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or manifest.get("version") != "v1.0":
        raise ValueError(f"{split_file}: expected a v1.0 split manifest")
    case_ids = manifest.get(split)
    if not isinstance(case_ids, list) or not case_ids or not all(map(_valid_case_id, case_ids)):
        raise ValueError(f"{split_file}: expected a nonempty list of case IDs for {split}")
    if len(case_ids) != len(set(case_ids)):
        raise ValueError(f"{split_file}: duplicate case IDs in {split}")
    return tuple(case_ids)


def p3_cohorts(split_file: Path) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    train, monitor, val = (split_cases(split_file, name) for name in ("train", "val_monitor", "val"))
    if (len(train), len(monitor), len(val)) != (338, 20, 73):
        raise ValueError("P3 requires 338 training, 20 monitoring and 73 validation subjects")
    if set(train) & set(val) or not set(monitor) <= set(val):
        raise ValueError("P3 training and validation must be disjoint, with monitoring inside validation")
    return train, monitor, val


def _case_path(proc_root: Path, case_id: str) -> Path:
    if not _valid_case_id(case_id):
        raise ValueError(f"Invalid proc_v1 case ID: {case_id!r}")
    return Path(proc_root) / f"{case_id}.npz"


def read_case(proc_root: Path, case_id: str, keys: tuple[str, ...]) -> dict[str, np.ndarray]:
    return _read_archive(_case_path(proc_root, case_id), keys)


def _read_archive(path: Path, keys: tuple[str, ...]) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as archive:
        missing = set(keys) - set(archive.files)
        if missing:
            raise ValueError(f"{path}: missing arrays {sorted(missing)}")
        arrays = {key: archive[key] for key in keys}
    for key, array in arrays.items():
        if array.shape != VOLUME_SHAPE or array.dtype != PROC_DTYPES[key]:
            raise ValueError(
                f"{path}: {key} must have shape {VOLUME_SHAPE} and dtype {PROC_DTYPES[key]}, "
                f"got {array.shape} and {array.dtype}"
            )
    if "brain" in arrays and np.any(arrays["brain"] > 1):
        raise ValueError(f"{path}: brain must be a binary mask")
    return arrays


def _prepare_case(
    proc_root: Path, cache_root: Path, case_id: str, keys: tuple[str, ...]
) -> Path:
    source = _case_path(proc_root, case_id).resolve(strict=True)
    stat = source.stat()
    signature = f"{source}:{stat.st_ino}:{stat.st_size}:{stat.st_mtime_ns}"
    version = hashlib.sha256(signature.encode()).hexdigest()[:20]
    cache = cache_root / case_id / version
    cache.mkdir(parents=True, exist_ok=True)
    missing = tuple(key for key in keys if not (cache / f"{key}.npy").is_file())
    if missing:
        arrays = _read_archive(source, missing)
        with TemporaryDirectory(prefix=".unpack-", dir=cache) as directory:
            scratch = Path(directory)
            for key, array in arrays.items():
                np.save(scratch / f"{key}.npy", array, allow_pickle=False)
            current = source.stat()
            if (stat.st_ino, stat.st_size, stat.st_mtime_ns) != (
                current.st_ino, current.st_size, current.st_mtime_ns
            ):
                raise RuntimeError(f"{source}: source changed while preparing its cache")
            for key in missing:
                os.replace(scratch / f"{key}.npy", cache / f"{key}.npy")
    return cache


def stack_slices(
    volumes: tuple[np.ndarray, ...], axial_indices: Sequence[int] | np.ndarray
) -> np.ndarray:
    """Return (batch, channels, x, y) with edge slices replicated along z."""
    indices = np.asarray(axial_indices, dtype=np.intp)
    neighbors = np.clip(indices[:, None] + (-1, 0, 1), 0, volumes[0].shape[0] - 1)
    return np.concatenate([volume[neighbors] for volume in volumes], axis=1).astype(np.float32)


class SliceDataset(Dataset):
    """Use slices with at least 5% brain coverage and optionally flip the RAS X axis."""

    def __init__(
        self,
        proc_root: Path,
        case_ids: Iterable[str],
        cache_root: Path,
        modalities: str = "t2",
        augment: bool = False,
        target_key: str = "flair",
    ) -> None:
        self.input_keys = ("flair",) if modalities == "flair" else MODALITIES[modalities]
        if target_key not in {"flair", "label"}:
            raise ValueError("Choose FLAIR or the foreground label as the slice target")
        self.target_key = target_key
        self.keys = tuple(dict.fromkeys((*self.input_keys, target_key, "brain")))
        self.augment = augment
        self.index: list[tuple[str, int]] = []
        self.case_paths: dict[str, Path] = {}
        min_pixels = 0.05 * VOLUME_SHAPE[1] * VOLUME_SHAPE[2]
        for case_id in case_ids:
            if case_id in self.case_paths:
                raise ValueError(f"Duplicate case ID: {case_id}")
            cache = _prepare_case(Path(proc_root), Path(cache_root), case_id, self.keys)
            self.case_paths[case_id] = cache
            brain = np.load(cache / "brain.npy", mmap_mode="r", allow_pickle=False)
            eligible = np.flatnonzero(np.count_nonzero(brain, axis=(1, 2)) >= min_pixels)
            self.index.extend((case_id, int(z)) for z in eligible)

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        case_id, z = self.index[index]
        paths = self.case_paths[case_id]
        arrays = {
            key: np.load(paths / f"{key}.npy", mmap_mode="r", allow_pickle=False)
            for key in self.keys
        }
        volumes = tuple(arrays[key] for key in self.input_keys)
        inputs = torch.from_numpy(stack_slices(volumes, [z])[0])
        target_plane = arrays[self.target_key][z:z + 1]
        if self.target_key == "label":
            target_plane = target_plane > 0
        target = torch.from_numpy(target_plane.astype(np.float32))
        brain = torch.from_numpy(arrays["brain"][z:z + 1].copy())
        if self.augment and torch.rand(()).item() < 0.5:
            # Stored spatial axes are (x, y), with RAS x running left to right.
            inputs, target, brain = (
                tensor.flip((-2,)) for tensor in (inputs, target, brain)
            )
        return inputs, target, brain
